import ast
import argparse
import csv
import gzip
import heapq
import json
import math
import os
import pickle
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import pandas as pd

try:
    import ujson as fast_json
except ImportError:
    fast_json = json


def make_output_dir(repo_root: Path) -> Path:
    output_dir = repo_root / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_cycle_configs(workspace_root: Path, project_root: Path, raw_2020_root: Optional[Path] = None, raw_2024_root: Optional[Path] = None):
    default_2020_root = Path(os.environ.get("ELECTION_RAW_ROOT_2020", r"D:/Twitter/US-Elections-2020"))
    default_2024_root = Path(
        os.environ.get("ELECTION_RAW_ROOT_2024", workspace_root / "rawdata" / "us_election_tweets" / "rawdata" / "x-24-us-election")
    )
    configs = {
        2020: {
            "label": "twitter_2020",
            "source_kind": "jsonl_gz",
            "raw_root": raw_2020_root or default_2020_root,
            "glob": "20*/*.jsonl.gz",
            "month_dir_start": "2020-05",
            "month_dir_end": "2021-01",
            "election_day": date(2020, 11, 3),
            "analysis_start": date(2020, 5, 1),
            "analysis_end": date(2021, 1, 2),
            "pre_start": date(2020, 5, 1),
            "pre_end": date(2020, 10, 31),
        },
        2024: {
            "label": "x_2024",
            "source_kind": "csv_gz",
            "raw_root": raw_2024_root or default_2024_root,
            "glob": "part_*/*.csv.gz",
            "election_day": date(2024, 11, 5),
            "analysis_start": date(2024, 5, 1),
            "analysis_end": date(2024, 11, 30),
            "pre_start": date(2024, 5, 1),
            "pre_end": date(2024, 10, 31),
        },
    }
    for cycle, config in configs.items():
        analysis_start_override = os.environ.get(f"ELECTION_ANALYSIS_START_{cycle}")
        analysis_end_override = os.environ.get(f"ELECTION_ANALYSIS_END_{cycle}")
        month_dir_start_override = os.environ.get(f"ELECTION_MONTH_DIR_START_{cycle}")
        month_dir_end_override = os.environ.get(f"ELECTION_MONTH_DIR_END_{cycle}")
        if analysis_start_override:
            config["analysis_start"] = date.fromisoformat(analysis_start_override)
        if analysis_end_override:
            config["analysis_end"] = date.fromisoformat(analysis_end_override)
        if month_dir_start_override:
            config["month_dir_start"] = month_dir_start_override
        if month_dir_end_override:
            config["month_dir_end"] = month_dir_end_override
    return configs


CORE_WINDOW_OFFSETS = {"pre_days": 30, "post_days": 60}
TOP_FRAUD_N = 100
TOP_HASHTAGS_2020 = 200
TOP_HASHTAGS_2024 = 500
ACCOUNT_METRICS = ("fraud_tweets", "fraud_retweets", "fraud_likes")
VALIDATION_CODING_COLUMNS = (
    "cycle",
    "tweet_id",
    "date",
    "username",
    "tweet_text",
    "url",
    "match_reason",
    "machine_category",
    "human_explicit_fraud",
    "human_integrity_discourse",
    "stance",
    "notes",
)
ACCOUNT_CODING_COLUMNS = (
    "cycle",
    "user_id_str",
    "username",
    "handle",
    "attention_elite",
    "fraud_tweets",
    "fraud_retweets",
    "fraud_likes",
    "fraud_replies",
    "fraud_quotes",
    "first_date",
    "last_date",
    "representative_url",
    "representative_tweet_text",
    "institutional_account_type",
    "account_type_notes",
)

ELECTION_ANCHOR_REGEX = re.compile(
    r"\b(?:election|vote|voter|ballot|poll|count|counting|certif(?:y|ied|ication)|elector|mail(?:-| )in|absentee|drop box|poll watcher)\b",
    re.IGNORECASE,
)
BROAD_PATTERNS = {
    "election integrity": re.compile(r"\belection integrity\b", re.IGNORECASE),
    "election security": re.compile(r"\belection security\b", re.IGNORECASE),
    "election interference": re.compile(r"\belection interference\b", re.IGNORECASE),
    "election audit": re.compile(r"\belection audits?\b", re.IGNORECASE),
    "forensic audit": re.compile(r"\bforensic audits?\b", re.IGNORECASE),
    "signature matching": re.compile(r"\bsignature matching\b", re.IGNORECASE),
    "drop box": re.compile(r"\bdrop boxes?\b", re.IGNORECASE),
    "absentee ballot": re.compile(r"\babsentee ballots?\b", re.IGNORECASE),
    "mail ballot": re.compile(r"\bmail ballots?\b", re.IGNORECASE),
    "mail-in ballot": re.compile(r"\bmail(?:-| )in ballots?\b", re.IGNORECASE),
    "ballot harvesting": re.compile(r"\bballot harvesting\b", re.IGNORECASE),
    "ballot curing": re.compile(r"\bballot curing\b", re.IGNORECASE),
    "misdated ballot": re.compile(r"\bmisdated ballots?\b", re.IGNORECASE),
    "undated ballot": re.compile(r"\bundated ballots?\b", re.IGNORECASE),
    "voter roll": re.compile(r"\bvoter rolls?\b", re.IGNORECASE),
    "poll watcher": re.compile(r"\bpoll watchers?\b", re.IGNORECASE),
    "vote counting": re.compile(r"\bvote counting\b", re.IGNORECASE),
    "counting ballots": re.compile(r"\bcounting ballots\b", re.IGNORECASE),
}
STRONG_PATTERNS = {
    "election fraud": re.compile(r"\belection fraud\b", re.IGNORECASE),
    "voter fraud": re.compile(r"\bvoter fraud\b", re.IGNORECASE),
    "vote fraud": re.compile(r"\bvote fraud\b", re.IGNORECASE),
    "rigged election": re.compile(r"\brigged election\b", re.IGNORECASE),
    "stolen election": re.compile(r"\bstolen election\b", re.IGNORECASE),
    "election stolen": re.compile(r"\belection stolen\b", re.IGNORECASE),
    "ballot stuffing": re.compile(r"\bballot stuff(?:ing|ings)\b", re.IGNORECASE),
    "fake ballot": re.compile(r"\bfake ballots?\b", re.IGNORECASE),
    "illegal ballot": re.compile(r"\billegal ballots?\b", re.IGNORECASE),
    "stop the steal": re.compile(r"\bstop the steal\b", re.IGNORECASE),
    "2020electionfraud": re.compile(r"2020electionfraud", re.IGNORECASE),
    "voter fraud organization": re.compile(r"\bvoter fraud organization\b", re.IGNORECASE),
}
# "Big Lie" is used mainly by critics of fraud claims, so it is tracked as a
# counter-narrative marker rather than as an explicit fraud allegation.
COUNTER_NARRATIVE_PATTERNS = {
    "big lie": re.compile(r"\bbig lie\b", re.IGNORECASE),
    "biglie": re.compile(r"biglie", re.IGNORECASE),
}
# Specific-allegation subset used for term-set robustness checks; excludes the
# generic phrases (election/voter/vote fraud) that are often used descriptively.
SPECIFIC_ALLEGATION_TERMS = frozenset(
    {"rigged election", "stolen election", "election stolen", "ballot stuffing", "fake ballot", "illegal ballot", "stop the steal", "2020electionfraud"}
)
METADATA_PATTERNS = {
    "electionfraud": re.compile(r"electionfraud", re.IGNORECASE),
    "voterfraud": re.compile(r"voterfraud", re.IGNORECASE),
    "stopthesteal": re.compile(r"stopthesteal", re.IGNORECASE),
    "audit": re.compile(r"audit", re.IGNORECASE),
    "integrity": re.compile(r"integrity", re.IGNORECASE),
    "election-security": re.compile(r"election[-_ ]security", re.IGNORECASE),
    "signature-matching": re.compile(r"signature[-_ ]matching", re.IGNORECASE),
    "drop-box": re.compile(r"drop[-_ ]box", re.IGNORECASE),
    "ballot-dispute": re.compile(r"ballot[-_ ](?:stuffing|harvesting|curing|integrity|security)", re.IGNORECASE),
}
CLAIM_FAMILY_PATTERNS = [
    ("stop_the_steal", re.compile(r"(?:\bstop the steal\b|stopthesteal)", re.IGNORECASE)),
    ("stolen_election", re.compile(r"(?:\bstolen election\b|\belection stolen\b|2020electionfraud)", re.IGNORECASE)),
    ("voter_fraud", re.compile(r"(?:\bvoter fraud\b|\bvote fraud\b|\bvoter fraud organization\b)", re.IGNORECASE)),
    ("ballot_stuffing", re.compile(r"(?:\bballot stuff(?:ing|ings)\b|\bfake ballots?\b)", re.IGNORECASE)),
    ("illegal_ballots", re.compile(r"\billegal ballots?\b", re.IGNORECASE)),
    ("rigged_election", re.compile(r"\brigged election\b", re.IGNORECASE)),
]
TRUTH_BENCHMARK = {
    "stolen_election": {
        "truth_status": "false",
        "source_note": "PolitiFact: claims that the 2020 election was stolen are false.",
        "source_url": "https://www.politifact.com/factchecks/2022/may/04/gateway-pundit/claims-2020-election-was-stolen-are-still-false/",
    },
    "voter_fraud": {
        "truth_status": "unsupported/unsubstantiated",
        "source_note": "Brennan Center summary of officials refuting widespread voter-fraud claims.",
        "source_url": "https://www.brennancenter.org/our-work/research-reports/their-own-words-officials-refuting-false-claims-voter-fraud",
    },
    "ballot_stuffing": {
        "truth_status": "false",
        "source_note": "FactCheck.org found no evidence for ballot-box stuffing claims.",
        "source_url": "https://www.factcheck.org/2020/12/nine-election-fraud-claims-none-credible/",
    },
    "illegal_ballots": {
        "truth_status": "unsupported/unsubstantiated",
        "source_note": "PolitiFact review: alleged illegal ballots did not establish a stolen election.",
        "source_url": "https://www.politifact.com/factchecks/2022/may/04/gateway-pundit/claims-2020-election-was-stolen-are-still-false/",
    },
    "stop_the_steal": {
        "truth_status": "false",
        "source_note": "PolitiFact review of stolen-election claims tied to Stop the Steal rhetoric.",
        "source_url": "https://www.politifact.com/factchecks/2022/may/04/gateway-pundit/claims-2020-election-was-stolen-are-still-false/",
    },
    "rigged_election": {
        "truth_status": "false",
        "source_note": "PolitiFact: 2020 election was not rigged or stolen.",
        "source_url": "https://www.politifact.com/factchecks/2025/apr/10/donald-trump/Chris-Krebs-cybersecurity-2020-election/",
    },
    "other_explicit_fraud": {
        "truth_status": "not coded",
        "source_note": "Catch-all for strong-match tweets not assigned to a coded claim family.",
        "source_url": "",
    },
}


def ensure_list(value):
    if value in (None, "", "nan", "None"):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return [value]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return [text]
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, tuple):
        return list(parsed)
    if isinstance(parsed, dict):
        return [parsed]
    return [parsed]


def ensure_dict(value):
    if isinstance(value, dict):
        return value
    if value in (None, "", "nan", "None"):
        return {}
    try:
        parsed = ast.literal_eval(str(value))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_num(value):
    if value in (None, "", "nan", "None"):
        return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


def safe_date(value):
    if value in (None, "", "nan", "None"):
        return None
    text = str(value)[:10]
    try:
        return date.fromisoformat(text)
    except Exception:
        return None


def iso_week_start(day_value):
    return (day_value - timedelta(days=day_value.weekday())).isoformat()


def parse_created_at(value):
    dt = datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
    return dt.astimezone(timezone.utc)


def iter_url_values(value):
    for item in ensure_list(value):
        if isinstance(item, dict):
            for key in ["expanded_url", "expandedUrl", "url", "shortUrl"]:
                url = item.get(key)
                if url:
                    yield str(url)
                    break
        elif item:
            yield str(item)


def extract_domain(value):
    if not value:
        return ""
    try:
        domain = urlparse(value).netloc.lower()
    except Exception:
        return ""
    return domain[4:] if domain.startswith("www.") else domain


def extract_hashtag_text_2024(row):
    tags = []
    for item in ensure_list(row.get("hashtags")):
        if isinstance(item, dict):
            tag = item.get("text") or item.get("tag") or item.get("name")
        else:
            tag = str(item)
        if tag:
            tags.append(str(tag).lstrip("#"))
    return " ".join(tags)


def extract_metadata_text_2024(row):
    bits = []
    bits.extend(iter_url_values(row.get("links")))
    bits.extend(iter_url_values(row.get("media")))
    return " ".join(bit for bit in bits if bit)


USER_FIELD_REGEXES_2024 = {
    "id": re.compile(r"'id': (\d+)"),
    "username": re.compile(r"'username': '([^']*)'"),
    "displayname": re.compile(r"'displayname': (?:'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\")"),
    "rawDescription": re.compile(r"'rawDescription': (?:'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\")"),
    "followersCount": re.compile(r"'followersCount': (\d+)"),
    "verified": re.compile(r"'verified': (True|False)"),
    "blue": re.compile(r"'blue': (True|False)"),
}


def parse_user_2024(value):
    """Extract user fields from the X-24 `user` column.

    The column is a Python repr that embeds `datetime.datetime(...)` values, so
    `ast.literal_eval` fails on it and previously returned an empty user (and an
    empty user ID) for most rows. Regex extraction avoids that failure.
    """
    text = str(value or "")
    fields = {}
    for key, pattern in USER_FIELD_REGEXES_2024.items():
        match = pattern.search(text)
        if not match:
            fields[key] = ""
            continue
        groups = [group for group in match.groups() if group is not None]
        fields[key] = groups[0] if groups else ""
    return fields


def normalize_2024_row(row):
    user = parse_user_2024(row.get("user"))
    day = safe_date(row.get("date"))
    if day is None:
        return None
    hashtags_text = extract_hashtag_text_2024(row)
    metadata_text = " ".join(filter(None, [hashtags_text, extract_metadata_text_2024(row)]))
    urls = list(iter_url_values(row.get("links")))
    primary_url = str(row.get("url") or (urls[0] if urls else ""))
    retweeted_tweet = row.get("retweetedTweet")
    tweet_text = str(row.get("text") or row.get("rawContent") or "")
    is_retweet = bool(
        row.get("retweetedTweetID") not in (None, "", "nan", "None")
        or retweeted_tweet not in (None, "", "nan", "None", "False")
        or tweet_text.startswith("RT @")
    )
    return {
        "cycle": 2024,
        "id": str(row.get("id") or row.get("id_str") or ""),
        "date": day.isoformat(),
        "timestamp": parse_num(row.get("epoch")),
        "tweet_text": tweet_text,
        "user_id_str": user["id"],
        # In X-24 the top-level `username` column is the handle (it matches the
        # tweet URL), while the nested user dict's `username` is the display name.
        "username": str(row.get("username") or ""),
        "display_name": user["username"] or user["displayname"],
        "user_description": user["rawDescription"],
        "followers_count": parse_num(user["followersCount"]),
        "verified": user["verified"] == "True" or user["blue"] == "True",
        "url": primary_url,
        "retweet_count": parse_num(row.get("retweetCount")),
        "like_count": parse_num(row.get("likeCount")),
        "reply_count": parse_num(row.get("replyCount")),
        "quote_count": parse_num(row.get("quoteCount")),
        "hashtags_text": hashtags_text,
        "metadata_text": metadata_text,
        "is_retweet": is_retweet,
        "is_reply": row.get("in_reply_to_status_id_str") not in (None, "", "nan", "None"),
        "is_quote": row.get("quotedTweet") not in (None, "", "nan", "None", "False"),
        "retweeted_user_id": str(row.get("retweetedUserID") or ""),
    }


def extract_hashtag_text_2020(obj):
    tags = []
    entities = obj.get("entities") or {}
    for item in entities.get("hashtags", []) or []:
        if isinstance(item, dict):
            tag = item.get("text")
        else:
            tag = str(item)
        if tag:
            tags.append(str(tag).lstrip("#"))
    return " ".join(tags)


def extract_metadata_text_2020(obj):
    urls = []
    entities = obj.get("entities") or {}
    for item in entities.get("urls", []) or []:
        if isinstance(item, dict):
            url = item.get("expanded_url") or item.get("url")
        else:
            url = str(item)
        if url:
            urls.append(str(url))
    return " ".join(filter(None, [extract_hashtag_text_2020(obj), " ".join(urls)]))


def normalize_2020_obj(obj):
    created_at = obj.get("created_at")
    if not created_at:
        return None
    dt = parse_created_at(created_at)
    hashtags_text = extract_hashtag_text_2020(obj)
    metadata_text = extract_metadata_text_2020(obj)
    urls = list(iter_url_values((obj.get("entities") or {}).get("urls")))
    primary_url = urls[0] if urls else ""
    retweeted_status = obj.get("retweeted_status") or {}
    user = obj.get("user") or {}
    return {
        "cycle": 2020,
        "id": str(obj.get("id_str") or obj.get("id") or ""),
        "date": dt.date().isoformat(),
        "timestamp": dt.timestamp(),
        "tweet_text": str(obj.get("full_text") or obj.get("text") or ""),
        "user_id_str": str(user.get("id_str") or user.get("id") or ""),
        "username": str(user.get("screen_name") or user.get("name") or ""),
        "display_name": str(user.get("name") or ""),
        "user_description": str(user.get("description") or ""),
        "followers_count": parse_num(user.get("followers_count")),
        "verified": bool(user.get("verified")),
        "url": primary_url,
        # For a retweet object these are the retweeted original's cumulative counts;
        # the v2 pipeline therefore excludes retweets from engagement totals.
        "retweet_count": parse_num(obj.get("retweet_count")),
        "like_count": parse_num(obj.get("favorite_count")),
        # The hydrated v1.1 objects carry no reply or quote counts.
        "reply_count": math.nan,
        "quote_count": math.nan,
        "hashtags_text": hashtags_text,
        "metadata_text": metadata_text,
        "is_retweet": bool(retweeted_status),
        "is_reply": bool(obj.get("in_reply_to_status_id_str")),
        "is_quote": bool(obj.get("is_quote_status")),
        "retweeted_user_id": str((retweeted_status.get("user") or {}).get("id_str") or (retweeted_status.get("user") or {}).get("id") or ""),
    }


def classify_record(record):
    text_basis = " ".join(filter(None, [record["tweet_text"], record["hashtags_text"], record["metadata_text"]]))
    metadata_text = record["metadata_text"]
    strong_terms = [term for term, pattern in STRONG_PATTERNS.items() if pattern.search(text_basis)]
    broad_terms = [term for term, pattern in BROAD_PATTERNS.items() if pattern.search(text_basis)]
    metadata_terms = [term for term, pattern in METADATA_PATTERNS.items() if pattern.search(metadata_text)]
    anchor_hit = bool(ELECTION_ANCHOR_REGEX.search(text_basis))
    strong_hit = bool(strong_terms)
    broad_hit = bool(broad_terms) and anchor_hit and not strong_hit
    metadata_hit = bool(metadata_terms) and not strong_hit and not broad_hit
    election_hit = anchor_hit or strong_hit or broad_hit or metadata_hit
    if strong_hit:
        reason = "strong_text_match"
    elif broad_hit:
        reason = "broad_text_plus_anchor"
    elif metadata_hit:
        reason = "url_or_metadata_match"
    else:
        reason = None
    counter_terms = [term for term, pattern in COUNTER_NARRATIVE_PATTERNS.items() if pattern.search(text_basis)]
    return {
        "election_hit": election_hit,
        "anchor_hit": anchor_hit,
        "match_reason": reason,
        "counter_terms": counter_terms,
        "bucket_terms": {
            "strong": strong_terms,
            "broad": broad_terms,
            "metadata": metadata_terms,
        },
    }


def classify_claim_family(text_basis):
    for family, pattern in CLAIM_FAMILY_PATTERNS:
        if pattern.search(text_basis):
            return family
    return "other_explicit_fraud"


def empty_metrics():
    return {"tweets": 0.0, "retweets": 0.0, "likes": 0.0, "replies": 0.0, "quotes": 0.0}


def update_metrics(target, key, record):
    metrics = target[key]
    metrics["tweets"] += 1
    metrics["retweets"] += record["retweet_count"]
    metrics["likes"] += record["like_count"]
    metrics["replies"] += record["reply_count"]
    metrics["quotes"] += record["quote_count"]


def metrics_to_df(counter_map, prefix, key_name):
    rows = []
    for key, metrics in sorted(counter_map.items()):
        row = {key_name: key}
        for metric_name, value in metrics.items():
            row[f"{prefix}_{metric_name}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def safe_share(num, den):
    return float(num) / float(den) if den else 0.0


def discover_cycle_files(config):
    files = sorted(config["raw_root"].glob(config["glob"]))
    month_dir_start = config.get("month_dir_start")
    month_dir_end = config.get("month_dir_end")
    if month_dir_start and month_dir_end:
        files = [path for path in files if month_dir_start <= path.parent.name <= month_dir_end]
    partition_filter = os.environ.get(f"ELECTION_PARTITIONS_{config['election_day'].year}")
    if partition_filter:
        allowed = {item.strip() for item in partition_filter.split(",") if item.strip()}
        files = [path for path in files if path.parent.name in allowed]
    return files


def partition_cycle_files(cycle, config):
    files = discover_cycle_files(config)
    print(f"Cycle {cycle}: discovered {len(files):,} files under {config['raw_root']}")
    parent_names = {path.parent.name for path in files}
    if len(parent_names) > 1:
        partitions = defaultdict(list)
        for path in files:
            partitions[path.parent.name].append(path)
        return dict(sorted(partitions.items()))
    return {"all": files}


def iter_records_from_files(config, files):
    for path in files:
        try:
            if config["source_kind"] == "csv_gz":
                with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for row in reader:
                        record = normalize_2024_row(row)
                        if record is not None:
                            yield record
            else:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        try:
                            obj = fast_json.loads(line)
                        except (json.JSONDecodeError, ValueError):
                            continue
                        record = normalize_2020_obj(obj)
                        if record is not None:
                            yield record
        except (EOFError, OSError, gzip.BadGzipFile) as exc:
            print(f"Skipping unreadable gzip file: {path} ({exc})")
            continue


def init_cycle_state():
    return {
        "raw_daily": Counter(),
        "election_daily": defaultdict(empty_metrics),
        "fraud_daily": defaultdict(empty_metrics),
        "integrity_daily": defaultdict(empty_metrics),
        "election_weekly": defaultdict(empty_metrics),
        "fraud_weekly": defaultdict(empty_metrics),
        "integrity_weekly": defaultdict(empty_metrics),
        "term_week_counter": Counter(),
        "bucket_week_counter": Counter(),
        "term_totals": Counter(),
        "bucket_totals": Counter(),
        "family_metrics": defaultdict(empty_metrics),
        "family_term_counts": defaultdict(Counter),
        "fraud_account_counts": Counter(),
        "fraud_hashtag_counts": Counter(),
        "top_fraud_heap": [],
        "top_counter": 0,
    }


def merge_metric_maps(target, source):
    for key, metrics in source.items():
        target_metrics = target[key]
        for metric_name, value in metrics.items():
            target_metrics[metric_name] += value


def merge_counter_of_counters(target, source):
    for key, counter in source.items():
        target[key].update(counter)


def merge_cycle_state(target, source):
    target["raw_daily"].update(source["raw_daily"])
    merge_metric_maps(target["election_daily"], source["election_daily"])
    merge_metric_maps(target["fraud_daily"], source["fraud_daily"])
    merge_metric_maps(target["integrity_daily"], source["integrity_daily"])
    merge_metric_maps(target["election_weekly"], source["election_weekly"])
    merge_metric_maps(target["fraud_weekly"], source["fraud_weekly"])
    merge_metric_maps(target["integrity_weekly"], source["integrity_weekly"])
    target["term_week_counter"].update(source["term_week_counter"])
    target["bucket_week_counter"].update(source["bucket_week_counter"])
    target["term_totals"].update(source["term_totals"])
    target["bucket_totals"].update(source["bucket_totals"])
    merge_metric_maps(target["family_metrics"], source["family_metrics"])
    merge_counter_of_counters(target["family_term_counts"], source["family_term_counts"])
    target["fraud_account_counts"].update(source["fraud_account_counts"])
    target["fraud_hashtag_counts"].update(source["fraud_hashtag_counts"])
    target["top_fraud_heap"] = sorted(target["top_fraud_heap"] + source["top_fraud_heap"], reverse=True)[:TOP_FRAUD_N]
    target["top_counter"] += source.get("top_counter", 0)


class CycleStateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "empty_metrics":
            return empty_metrics
        return super().find_class(module, name)


def load_state_file(state_path: Path):
    main_module = sys.modules.get("__main__")
    if main_module is not None and not hasattr(main_module, "empty_metrics"):
        setattr(main_module, "empty_metrics", empty_metrics)
    with state_path.open("rb") as state_handle:
        return CycleStateUnpickler(state_handle).load()


def validate_state_file(state_path: Path):
    try:
        state = load_state_file(state_path)
    except Exception as exc:
        return False, exc
    required_keys = {
        "raw_daily",
        "election_daily",
        "fraud_daily",
        "integrity_daily",
        "election_weekly",
        "fraud_weekly",
        "integrity_weekly",
        "term_week_counter",
        "bucket_week_counter",
        "term_totals",
        "bucket_totals",
        "family_metrics",
        "family_term_counts",
        "fraud_account_counts",
        "fraud_hashtag_counts",
        "top_fraud_heap",
        "top_counter",
    }
    if not isinstance(state, dict) or not required_keys.issubset(state.keys()):
        return False, ValueError(f"Incomplete state file: {state_path}")
    return True, None


def process_record_into_state(state, record, cycle, config, integrity_handle=None):
    analysis_start = config["analysis_start"]
    analysis_end = config["analysis_end"]
    day = safe_date(record["date"])
    if day is None or day < analysis_start or day > analysis_end:
        return

    state["raw_daily"][record["date"]] += 1
    classification = classify_record(record)
    if not classification["election_hit"]:
        return

    week = iso_week_start(day)
    update_metrics(state["election_daily"], record["date"], record)
    update_metrics(state["election_weekly"], week, record)

    reason = classification["match_reason"]
    if reason is None:
        return

    text_basis = " ".join(filter(None, [record["tweet_text"], record["hashtags_text"], record["metadata_text"]]))
    for bucket, terms in classification["bucket_terms"].items():
        if terms:
            state["bucket_week_counter"][(week, bucket)] += 1
            state["bucket_totals"][bucket] += 1
            for term in terms:
                state["term_week_counter"][(week, term)] += 1
                state["term_totals"][term] += 1

    if integrity_handle is not None:
        integrity_record = {
            **record,
            "match_reason": reason,
            "strong_terms": classification["bucket_terms"]["strong"],
            "broad_terms": classification["bucket_terms"]["broad"],
            "metadata_terms": classification["bucket_terms"]["metadata"],
        }
        integrity_handle.write(json.dumps(integrity_record, ensure_ascii=False) + "\n")

    if reason != "strong_text_match":
        update_metrics(state["integrity_daily"], record["date"], record)
        update_metrics(state["integrity_weekly"], week, record)
        return

    update_metrics(state["fraud_daily"], record["date"], record)
    update_metrics(state["fraud_weekly"], week, record)
    family = classify_claim_family(text_basis)
    update_metrics(state["family_metrics"], family, record)
    for term in classification["bucket_terms"]["strong"]:
        state["family_term_counts"][family][term] += 1
    state["fraud_account_counts"][record["user_id_str"]] += 1
    for tag in record["hashtags_text"].split():
        if tag:
            state["fraud_hashtag_counts"][tag.lower()] += 1

    top_item = (
        record["retweet_count"],
        record["like_count"],
        record["id"],
        state["top_counter"],
        {
            "cycle": cycle,
            "id": record["id"],
            "date": record["date"],
            "week": week,
            "tweet_text": record["tweet_text"],
            "url": record["url"],
            "retweetCount": record["retweet_count"],
            "likeCount": record["like_count"],
            "replyCount": record["reply_count"],
            "quoteCount": record["quote_count"],
            "claim_family": family,
            "matched_terms": ", ".join(classification["bucket_terms"]["strong"]),
            "truth_status": TRUTH_BENCHMARK.get(family, TRUTH_BENCHMARK["other_explicit_fraud"])["truth_status"],
            "source_note": TRUTH_BENCHMARK.get(family, TRUTH_BENCHMARK["other_explicit_fraud"])["source_note"],
            "source_url": TRUTH_BENCHMARK.get(family, TRUTH_BENCHMARK["other_explicit_fraud"])["source_url"],
        },
    )
    state["top_counter"] += 1
    if len(state["top_fraud_heap"]) < TOP_FRAUD_N:
        heapq.heappush(state["top_fraud_heap"], top_item)
    else:
        heapq.heappushpop(state["top_fraud_heap"], top_item)


def process_partition(cycle, config, partition_name, files, output_dir_str):
    output_dir = Path(output_dir_str)
    state_dir = output_dir / "_partition_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    write_integrity_jsonl = os.environ.get("ELECTION_WRITE_INTEGRITY_JSONL", "1") != "0"
    integrity_temp_path = None
    integrity_handle = None
    if write_integrity_jsonl:
        temp_dir = output_dir / "_partition_integrity"
        temp_dir.mkdir(parents=True, exist_ok=True)
        integrity_temp_path = temp_dir / f"tweets_election_integrity_{cycle}_{partition_name}.jsonl"
    state_temp_path = state_dir / f"cycle_state_{cycle}_{partition_name}.pkl"
    state = init_cycle_state()
    if integrity_temp_path is not None:
        integrity_handle = integrity_temp_path.open("w", encoding="utf-8")
    try:
        for record in iter_records_from_files(config, files):
            process_record_into_state(state, record, cycle, config, integrity_handle=integrity_handle)
    finally:
        if integrity_handle is not None:
            integrity_handle.close()
    with state_temp_path.open("wb") as state_handle:
        pickle.dump(state, state_handle, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        "partition_name": partition_name,
        "integrity_path": str(integrity_temp_path) if integrity_temp_path is not None else "",
        "state_path": str(state_temp_path),
    }


def run_cycle_pipeline(cycle, config, output_dir: Path):
    analysis_start = config["analysis_start"]
    analysis_end = config["analysis_end"]
    election_day = config["election_day"]
    core_start = election_day - timedelta(days=CORE_WINDOW_OFFSETS["pre_days"])
    core_end_target = election_day + timedelta(days=CORE_WINDOW_OFFSETS["post_days"])
    core_end = min(core_end_target, analysis_end)

    partitions = partition_cycle_files(cycle, config)
    max_workers_default = max(1, min(len(partitions), max(1, (os.cpu_count() or 2) - 1)))
    max_workers = int(os.environ.get("ELECTION_MAX_WORKERS", max_workers_default))
    partition_results = []
    partitions_to_process = []

    state_dir = output_dir / "_partition_state"
    for partition_name, files in partitions.items():
        state_path = state_dir / f"cycle_state_{cycle}_{partition_name}.pkl"
        is_valid, error = validate_state_file(state_path) if state_path.exists() else (False, None)
        if is_valid:
            print(f"Cycle {cycle}: reusing partition {partition_name} from {state_path.name}")
            partition_results.append(
                {
                    "partition_name": partition_name,
                    "integrity_path": "",
                    "state_path": str(state_path),
                }
            )
        else:
            if state_path.exists() and error is not None:
                print(f"Cycle {cycle}: rebuilding invalid partition {partition_name} ({error})")
            partitions_to_process.append((partition_name, files))

    if len(partitions_to_process) == 1 or max_workers == 1:
        for partition_name, files in partitions_to_process:
            print(f"Cycle {cycle}: processing partition {partition_name} ({len(files):,} files)")
            partition_results.append(process_partition(cycle, config, partition_name, files, str(output_dir)))
    elif partitions_to_process:
        print(f"Cycle {cycle}: processing {len(partitions_to_process)} partitions with up to {max_workers} workers")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(process_partition, cycle, config, partition_name, files, str(output_dir)): partition_name
                for partition_name, files in partitions_to_process
            }
            for future in as_completed(future_map):
                partition_name = future_map[future]
                partition_results.append(future.result())
                print(f"Cycle {cycle}: finished partition {partition_name}")
    else:
        print(f"Cycle {cycle}: all partitions already available from checkpoint state files")

    state = init_cycle_state()
    for partition_result in partition_results:
        merge_cycle_state(state, load_state_file(Path(partition_result["state_path"])))

    raw_daily = state["raw_daily"]
    election_daily = state["election_daily"]
    fraud_daily = state["fraud_daily"]
    integrity_daily = state["integrity_daily"]
    election_weekly = state["election_weekly"]
    fraud_weekly = state["fraud_weekly"]
    integrity_weekly = state["integrity_weekly"]
    term_week_counter = state["term_week_counter"]
    bucket_week_counter = state["bucket_week_counter"]
    term_totals = state["term_totals"]
    bucket_totals = state["bucket_totals"]
    family_metrics = state["family_metrics"]
    family_term_counts = state["family_term_counts"]
    fraud_account_counts = state["fraud_account_counts"]
    fraud_hashtag_counts = state["fraud_hashtag_counts"]
    top_fraud_heap = state["top_fraud_heap"]

    integrity_path = output_dir / f"tweets_election_integrity_{cycle}.jsonl"
    if os.environ.get("ELECTION_WRITE_INTEGRITY_JSONL", "1") != "0":
        with integrity_path.open("w", encoding="utf-8") as integrity_handle:
            for partition_result in sorted(partition_results, key=lambda item: item["partition_name"]):
                integrity_path_value = partition_result.get("integrity_path")
                if not integrity_path_value:
                    continue
                part_path = Path(integrity_path_value)
                if not part_path.exists():
                    continue
                with part_path.open("r", encoding="utf-8") as part_handle:
                    for line in part_handle:
                        integrity_handle.write(line)

    raw_weekly = Counter()
    for day_text, count_value in raw_daily.items():
        raw_weekly[iso_week_start(safe_date(day_text))] += count_value

    weekly = metrics_to_df(election_weekly, "election", "week")
    for prefix, data_map in [("fraud", fraud_weekly), ("integrity", integrity_weekly)]:
        weekly = weekly.merge(metrics_to_df(data_map, prefix, "week"), on="week", how="left")
    weekly = weekly.fillna(0).sort_values("week").reset_index(drop=True)
    for share_col, num_col, den_col in [
        ("fraud_share_of_election_tweets", "fraud_tweets", "election_tweets"),
        ("fraud_share_of_election_retweets", "fraud_retweets", "election_retweets"),
        ("fraud_share_of_election_likes", "fraud_likes", "election_likes"),
        ("fraud_share_of_election_replies", "fraud_replies", "election_replies"),
        ("fraud_share_of_election_quotes", "fraud_quotes", "election_quotes"),
        ("integrity_share_of_election_tweets", "integrity_tweets", "election_tweets"),
    ]:
        weekly[share_col] = [safe_share(a, b) for a, b in zip(weekly[num_col], weekly[den_col])]
    weekly["fraud_retweets_per_tweet"] = [safe_share(a, b) for a, b in zip(weekly["fraud_retweets"], weekly["fraud_tweets"])]
    weekly["election_retweets_per_tweet"] = [safe_share(a, b) for a, b in zip(weekly["election_retweets"], weekly["election_tweets"])]
    weekly["fraud_likes_per_tweet"] = [safe_share(a, b) for a, b in zip(weekly["fraud_likes"], weekly["fraud_tweets"])]
    weekly["election_likes_per_tweet"] = [safe_share(a, b) for a, b in zip(weekly["election_likes"], weekly["election_tweets"])]
    weekly.to_csv(output_dir / f"election_fraud_salience_weekly_{cycle}.csv", index=False)

    term_weekly = pd.DataFrame(
        [{"week": week, "term": term, "count": count_value} for (week, term), count_value in sorted(term_week_counter.items())]
    )
    bucket_weekly = pd.DataFrame(
        [{"week": week, "bucket": bucket, "count": count_value} for (week, bucket), count_value in sorted(bucket_week_counter.items())]
    )
    raw_weekly_df = pd.DataFrame([{"week": week, "raw_tweet_count": count_value} for week, count_value in sorted(raw_weekly.items())])
    term_totals_df = pd.DataFrame([{"term": term, "count": count_value} for term, count_value in term_totals.most_common()])
    bucket_totals_df = pd.DataFrame([{"bucket": bucket, "count": count_value} for bucket, count_value in bucket_totals.most_common()])
    if not term_totals_df.empty:
        term_totals_df["share_of_term_hits"] = term_totals_df["count"] / term_totals_df["count"].sum()
    if not bucket_totals_df.empty:
        bucket_totals_df["share_of_term_hits"] = bucket_totals_df["count"] / bucket_totals_df["count"].sum()
    term_weekly = (
        term_weekly.merge(raw_weekly_df, on="week", how="left")
        if not term_weekly.empty
        else pd.DataFrame(columns=["week", "term", "count", "raw_tweet_count"])
    )
    bucket_weekly = (
        bucket_weekly.merge(raw_weekly_df, on="week", how="left")
        if not bucket_weekly.empty
        else pd.DataFrame(columns=["week", "bucket", "count", "raw_tweet_count"])
    )
    if not term_weekly.empty:
        term_weekly["share_of_raw_tweets"] = term_weekly["count"] / term_weekly["raw_tweet_count"].replace(0, pd.NA)
    if not bucket_weekly.empty:
        bucket_weekly["share_of_raw_tweets"] = bucket_weekly["count"] / bucket_weekly["raw_tweet_count"].replace(0, pd.NA)

    term_weekly.to_csv(output_dir / f"filter_term_weekly_counts_{cycle}.csv", index=False)
    bucket_weekly.to_csv(output_dir / f"filter_bucket_weekly_counts_{cycle}.csv", index=False)
    raw_weekly_df.to_csv(output_dir / f"raw_weekly_counts_{cycle}.csv", index=False)
    term_totals_df.to_csv(output_dir / f"filter_term_totals_{cycle}.csv", index=False)
    bucket_totals_df.to_csv(output_dir / f"filter_bucket_totals_{cycle}.csv", index=False)
    term_weekly.to_csv(output_dir / f"filter_term_weekly_shares_{cycle}.csv", index=False)
    bucket_weekly.to_csv(output_dir / f"filter_bucket_weekly_shares_{cycle}.csv", index=False)

    daily = metrics_to_df(election_daily, "election", "date")
    for prefix, data_map in [("fraud", fraud_daily), ("integrity", integrity_daily)]:
        daily = daily.merge(metrics_to_df(data_map, prefix, "date"), on="date", how="left")
    daily = daily.fillna(0).sort_values("date").reset_index(drop=True)
    daily["days_since_election"] = daily["date"].map(lambda x: (safe_date(x) - election_day).days)
    daily["fraud_share_of_election_tweets"] = [safe_share(a, b) for a, b in zip(daily["fraud_tweets"], daily["election_tweets"])]
    daily["fraud_share_of_election_retweets"] = [safe_share(a, b) for a, b in zip(daily["fraud_retweets"], daily["election_retweets"])]
    post_daily = daily[(daily["days_since_election"] >= 0) & (daily["days_since_election"] <= CORE_WINDOW_OFFSETS["post_days"])].copy()

    totals = {
        "election": {metric: float(daily[f"election_{metric}"].sum()) for metric in ["tweets", "retweets", "likes", "replies", "quotes"]},
        "fraud": {metric: float(daily[f"fraud_{metric}"].sum()) for metric in ["tweets", "retweets", "likes", "replies", "quotes"]},
        "integrity": {metric: float(daily[f"integrity_{metric}"].sum()) for metric in ["tweets", "retweets", "likes", "replies", "quotes"]},
    }
    comparison_df = pd.DataFrame(
        [
            {
                "cycle": cycle,
                "category": "explicit_fraud_claims",
                "total_tweets": int(totals["fraud"]["tweets"]),
                "share_of_election_tweets": safe_share(totals["fraud"]["tweets"], totals["election"]["tweets"]),
                "total_retweets": int(round(totals["fraud"]["retweets"])),
                "share_of_election_retweets": safe_share(totals["fraud"]["retweets"], totals["election"]["retweets"]),
                "total_likes": int(round(totals["fraud"]["likes"])),
                "share_of_election_likes": safe_share(totals["fraud"]["likes"], totals["election"]["likes"]),
                "total_replies": int(round(totals["fraud"]["replies"])),
                "share_of_election_replies": safe_share(totals["fraud"]["replies"], totals["election"]["replies"]),
                "total_quotes": int(round(totals["fraud"]["quotes"])),
                "share_of_election_quotes": safe_share(totals["fraud"]["quotes"], totals["election"]["quotes"]),
                "mean_retweets_per_tweet": safe_share(totals["fraud"]["retweets"], totals["fraud"]["tweets"]),
                "mean_likes_per_tweet": safe_share(totals["fraud"]["likes"], totals["fraud"]["tweets"]),
            },
            {
                "cycle": cycle,
                "category": "broader_integrity_discourse",
                "total_tweets": int(totals["integrity"]["tweets"]),
                "share_of_election_tweets": safe_share(totals["integrity"]["tweets"], totals["election"]["tweets"]),
                "total_retweets": int(round(totals["integrity"]["retweets"])),
                "share_of_election_retweets": safe_share(totals["integrity"]["retweets"], totals["election"]["retweets"]),
                "total_likes": int(round(totals["integrity"]["likes"])),
                "share_of_election_likes": safe_share(totals["integrity"]["likes"], totals["election"]["likes"]),
                "total_replies": int(round(totals["integrity"]["replies"])),
                "share_of_election_replies": safe_share(totals["integrity"]["replies"], totals["election"]["replies"]),
                "total_quotes": int(round(totals["integrity"]["quotes"])),
                "share_of_election_quotes": safe_share(totals["integrity"]["quotes"], totals["election"]["quotes"]),
                "mean_retweets_per_tweet": safe_share(totals["integrity"]["retweets"], totals["integrity"]["tweets"]),
                "mean_likes_per_tweet": safe_share(totals["integrity"]["likes"], totals["integrity"]["tweets"]),
            },
            {
                "cycle": cycle,
                "category": "all_election_tweets",
                "total_tweets": int(totals["election"]["tweets"]),
                "share_of_election_tweets": 1.0,
                "total_retweets": int(round(totals["election"]["retweets"])),
                "share_of_election_retweets": 1.0,
                "total_likes": int(round(totals["election"]["likes"])),
                "share_of_election_likes": 1.0,
                "total_replies": int(round(totals["election"]["replies"])),
                "share_of_election_replies": 1.0,
                "total_quotes": int(round(totals["election"]["quotes"])),
                "share_of_election_quotes": 1.0,
                "mean_retweets_per_tweet": safe_share(totals["election"]["retweets"], totals["election"]["tweets"]),
                "mean_likes_per_tweet": safe_share(totals["election"]["likes"], totals["election"]["tweets"]),
            },
        ]
    )
    comparison_df.to_csv(output_dir / f"election_fraud_salience_comparison_{cycle}.csv", index=False)

    family_rows = []
    fraud_retweet_total = totals["fraud"]["retweets"]
    for family, metrics in sorted(family_metrics.items(), key=lambda item: item[1]["retweets"], reverse=True):
        family_rows.append(
            {
                "cycle": cycle,
                "claim_family": family,
                "total_tweets": int(metrics["tweets"]),
                "total_retweets": int(round(metrics["retweets"])),
                "share_of_fraud_retweets": safe_share(metrics["retweets"], fraud_retweet_total),
                "truth_status": TRUTH_BENCHMARK.get(family, TRUTH_BENCHMARK["other_explicit_fraud"])["truth_status"],
                "representative_terms": ", ".join(term for term, _ in family_term_counts[family].most_common(5)),
            }
        )
    family_df = pd.DataFrame(family_rows)
    if not family_df.empty:
        family_df["retweet_share_rank"] = family_df["share_of_fraud_retweets"].rank(method="dense", ascending=False).astype(int)
    family_df.to_csv(output_dir / f"election_fraud_claim_family_concentration_{cycle}.csv", index=False)
    family_df[
        ["claim_family", "total_tweets", "total_retweets", "share_of_fraud_retweets", "truth_status", "retweet_share_rank"]
    ].to_csv(output_dir / f"election_fraud_claim_family_summary_{cycle}.csv", index=False)

    pd.DataFrame([{"claim_family": family, **payload} for family, payload in TRUTH_BENCHMARK.items()]).to_csv(
        output_dir / f"election_fraud_truth_benchmark_{cycle}.csv", index=False
    )

    top_fraud_records = [item[-1] for item in sorted(top_fraud_heap, reverse=True)]
    pd.DataFrame(top_fraud_records).to_csv(output_dir / f"election_fraud_high_salience_tweets_{cycle}.csv", index=False)

    observed_raw_days = sorted(raw_daily)
    all_days = [analysis_start + timedelta(days=i) for i in range((analysis_end - analysis_start).days + 1)]
    missing_raw_days = [day.isoformat() for day in all_days if day.isoformat() not in raw_daily]
    summary_payload = {
        "cycle": cycle,
        "label": config["label"],
        "analysis_window": {"start": analysis_start.isoformat(), "end": analysis_end.isoformat()},
        "pre_window": {"start": config["pre_start"].isoformat(), "end": config["pre_end"].isoformat()},
        "core_window": {"start": core_start.isoformat(), "target_end": core_end_target.isoformat(), "available_end": core_end.isoformat()},
        "files_discovered": len(sorted(config["raw_root"].glob(config["glob"]))),
        "raw_days_observed": len(observed_raw_days),
        "missing_raw_days": missing_raw_days,
        "comparison": comparison_df.to_dict(orient="records"),
        "mean_weekly_fraud_share_of_election_tweets": float(weekly["fraud_share_of_election_tweets"].mean()) if not weekly.empty else 0.0,
        "mean_weekly_fraud_share_of_election_retweets": float(weekly["fraud_share_of_election_retweets"].mean()) if not weekly.empty else 0.0,
        "mean_weekly_fraud_share_of_election_likes": float(weekly["fraud_share_of_election_likes"].mean()) if not weekly.empty else 0.0,
        "max_weekly_fraud_share_of_election_tweets": float(weekly["fraud_share_of_election_tweets"].max()) if not weekly.empty else 0.0,
        "max_weekly_fraud_share_of_election_retweets": float(weekly["fraud_share_of_election_retweets"].max()) if not weekly.empty else 0.0,
        "max_weekly_fraud_share_of_election_likes": float(weekly["fraud_share_of_election_likes"].max()) if not weekly.empty else 0.0,
        "top_claim_families_by_retweet_share": family_df[["claim_family", "share_of_fraud_retweets", "truth_status"]].head(5).to_dict(orient="records")
        if not family_df.empty
        else [],
        "top_fraud_hashtags": fraud_hashtag_counts.most_common(20),
    }
    (output_dir / f"summary_{cycle}.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"Cycle {cycle}: election tweets={int(totals['election']['tweets']):,}, fraud tweets={int(totals['fraud']['tweets']):,}")
    return {
        "cycle": cycle,
        "config": config,
        "weekly": weekly,
        "daily": daily,
        "post_daily": post_daily,
        "comparison_df": comparison_df,
        "family_df": family_df,
        "fraud_accounts": fraud_account_counts,
        "fraud_hashtags": fraud_hashtag_counts,
    }


def run_cross_cycle_pipeline(
    repo_root: Path,
    workspace_root: Path,
    output_dir: Optional[Path] = None,
    raw_2020_root: Optional[Path] = None,
    raw_2024_root: Optional[Path] = None,
):
    output_dir = output_dir or make_output_dir(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    cycle_configs = build_cycle_configs(workspace_root, repo_root, raw_2020_root=raw_2020_root, raw_2024_root=raw_2024_root)
    cycle_filter = os.environ.get("ELECTION_CYCLES")
    if cycle_filter:
        allowed_cycles = {int(item.strip()) for item in cycle_filter.split(",") if item.strip()}
        cycle_configs = {cycle: config for cycle, config in cycle_configs.items() if cycle in allowed_cycles}
    cycle_results = {cycle: run_cycle_pipeline(cycle, config, output_dir) for cycle, config in cycle_configs.items()}

    if set(cycle_results) != {2020, 2024}:
        return cycle_results

    comparison_cross_cycle = pd.concat([result["comparison_df"] for result in cycle_results.values()], ignore_index=True)
    comparison_cross_cycle.to_csv(output_dir / "election_fraud_salience_comparison_cross_cycle.csv", index=False)

    family_frames = []
    for cycle, result in cycle_results.items():
        frame = result["family_df"][
            ["claim_family", "total_tweets", "total_retweets", "share_of_fraud_retweets", "truth_status"]
        ].copy()
        frame = frame.rename(
            columns={
                "total_tweets": f"total_tweets_{cycle}",
                "total_retweets": f"total_retweets_{cycle}",
                "share_of_fraud_retweets": f"share_of_fraud_retweets_{cycle}",
                "truth_status": f"truth_status_{cycle}",
            }
        )
        family_frames.append(frame)
    family_overlap = family_frames[0].merge(family_frames[1], on="claim_family", how="outer")
    family_overlap["present_2020"] = family_overlap["total_tweets_2020"].fillna(0) > 0
    family_overlap["present_2024"] = family_overlap["total_tweets_2024"].fillna(0) > 0
    family_overlap.to_csv(output_dir / "election_fraud_claim_family_overlap_cross_cycle.csv", index=False)

    hashtags_2020 = [tag for tag, _ in cycle_results[2020]["fraud_hashtags"].most_common(TOP_HASHTAGS_2020)]
    hashtags_2024 = [tag for tag, _ in cycle_results[2024]["fraud_hashtags"].most_common(TOP_HASHTAGS_2024)]
    shared_hashtags = sorted(set(hashtags_2020) & set(hashtags_2024))

    accounts_2020 = cycle_results[2020]["fraud_accounts"]
    accounts_2024 = cycle_results[2024]["fraud_accounts"]
    threshold_2020 = pd.Series(list(accounts_2020.values())).quantile(0.9) if accounts_2020 else math.nan
    threshold_2024 = pd.Series(list(accounts_2024.values())).quantile(0.9) if accounts_2024 else math.nan
    top_accounts_2020 = {acct for acct, cnt in accounts_2020.items() if cnt >= threshold_2020} if accounts_2020 else set()
    top_accounts_2024 = {acct for acct, cnt in accounts_2024.items() if cnt >= threshold_2024} if accounts_2024 else set()

    persistence_rows = [
        {
            "metric": "hashtag_overlap_top200_2020_vs_top500_2024",
            "value": safe_share(len(shared_hashtags), len(set(hashtags_2020))) if hashtags_2020 else 0.0,
            "numerator": len(shared_hashtags),
            "denominator": len(set(hashtags_2020)),
        },
        {
            "metric": "claim_family_overlap",
            "value": safe_share(
                int((family_overlap["present_2020"] & family_overlap["present_2024"]).sum()),
                int((family_overlap["present_2020"] | family_overlap["present_2024"]).sum()),
            ),
            "numerator": int((family_overlap["present_2020"] & family_overlap["present_2024"]).sum()),
            "denominator": int((family_overlap["present_2020"] | family_overlap["present_2024"]).sum()),
        },
        {
            "metric": "high_activity_account_overlap_2020_to_2024",
            "value": safe_share(len(top_accounts_2020 & top_accounts_2024), len(top_accounts_2020)) if top_accounts_2020 else 0.0,
            "numerator": len(top_accounts_2020 & top_accounts_2024),
            "denominator": len(top_accounts_2020),
        },
    ]
    pd.DataFrame(persistence_rows).to_csv(output_dir / "election_fraud_persistence_cross_cycle.csv", index=False)

    post_decay_cross_cycle = pd.concat(
        [result["post_daily"].assign(cycle=cycle) for cycle, result in cycle_results.items()],
        ignore_index=True,
    )
    post_decay_cross_cycle.to_csv(output_dir / "election_fraud_decay_daily_cross_cycle.csv", index=False)

    print("Saved comparative cross-cycle outputs:")
    print("- election_fraud_salience_comparison_cross_cycle.csv")
    print("- election_fraud_claim_family_overlap_cross_cycle.csv")
    print("- election_fraud_persistence_cross_cycle.csv")
    print("- election_fraud_decay_daily_cross_cycle.csv")
    return cycle_results


def infer_machine_category(match_reason):
    if match_reason in {"strong_text", "strong_text_match"}:
        return "explicit_fraud_claim"
    if match_reason in {"broad_text_plus_anchor", "metadata", "url_or_metadata_match"}:
        return "broader_integrity_discourse"
    return "uncategorized_integrity_match"


def reservoir_add(bucket, record, sample_size, rng):
    seen = bucket["seen"] + 1
    bucket["seen"] = seen
    sample = bucket["sample"]
    if len(sample) < sample_size:
        sample.append(record)
        return
    replacement_index = rng.randrange(seen)
    if replacement_index < sample_size:
        sample[replacement_index] = record


def read_jsonl_validation_sample(path, cycle, sample_size, rng):
    buckets = defaultdict(lambda: {"seen": 0, "sample": []})
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            tweet = json.loads(line)
            match_reason = tweet.get("match_reason", "")
            record = {
                "cycle": cycle,
                "tweet_id": tweet.get("id", ""),
                "date": tweet.get("date", ""),
                "username": tweet.get("username", ""),
                "tweet_text": tweet.get("tweet_text", ""),
                "url": tweet.get("url", ""),
                "match_reason": match_reason,
                "machine_category": infer_machine_category(match_reason),
                "human_explicit_fraud": "",
                "human_integrity_discourse": "",
                "stance": "",
                "notes": "",
            }
            reservoir_add(buckets[match_reason], record, sample_size, rng)
    return buckets


def write_validation_sample(processed_dir, sample_size, seed):
    rng = random.Random(seed)
    records = []
    summary_rows = []
    for cycle in (2020, 2024):
        jsonl_path = processed_dir / f"tweets_election_integrity_{cycle}.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Missing validation input: {jsonl_path}")
        buckets = read_jsonl_validation_sample(jsonl_path, cycle, sample_size, rng)
        for match_reason, bucket in sorted(buckets.items()):
            summary_rows.append(
                {
                    "cycle": cycle,
                    "match_reason": match_reason,
                    "records_seen": bucket["seen"],
                    "records_sampled": len(bucket["sample"]),
                }
            )
            records.extend(bucket["sample"])

    records = sorted(records, key=lambda row: (row["cycle"], row["match_reason"], str(row["tweet_id"])))
    sample_path = processed_dir / "classifier_validation_sample.csv"
    with sample_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=VALIDATION_CODING_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    summary_path = processed_dir / "classifier_validation_sample_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    return sample_path, summary_path


def normalize_label(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def is_yes(value):
    return normalize_label(value) in {"1", "y", "yes", "true", "explicit", "fraud"}


def summarize_completed_validation_labels(processed_dir):
    sample_path = processed_dir / "classifier_validation_sample.csv"
    labels = pd.read_csv(sample_path)
    completed = labels[
        labels["human_explicit_fraud"].apply(normalize_label).ne("")
        | labels["human_integrity_discourse"].apply(normalize_label).ne("")
        | labels["stance"].apply(normalize_label).ne("")
    ].copy()

    rows = []
    for category, group in completed.groupby("machine_category"):
        explicit_yes = group["human_explicit_fraud"].apply(is_yes)
        integrity_yes = group["human_integrity_discourse"].apply(is_yes)
        rows.append(
            {
                "machine_category": category,
                "coded_n": len(group),
                "human_explicit_fraud_yes": int(explicit_yes.sum()),
                "human_integrity_discourse_yes": int(integrity_yes.sum()),
                "explicit_fraud_precision_like_rate": explicit_yes.mean() if len(group) else pd.NA,
                "integrity_precision_like_rate": integrity_yes.mean() if len(group) else pd.NA,
            }
        )

    stance_counts = Counter(completed["stance"].apply(normalize_label))
    stance_rows = [{"stance": stance, "count": count} for stance, count in sorted(stance_counts.items()) if stance]

    diagnostics_path = processed_dir / "classifier_validation_diagnostics.csv"
    pd.DataFrame(rows).to_csv(diagnostics_path, index=False)
    stance_path = processed_dir / "classifier_validation_stance_counts.csv"
    pd.DataFrame(stance_rows).to_csv(stance_path, index=False)
    return diagnostics_path, stance_path


def account_safe_int(value):
    if value in (None, "", "nan"):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def extract_handle(url):
    if not url:
        return ""
    parsed = urlparse(str(url))
    host = parsed.netloc.lower()
    if not any(domain in host for domain in ("twitter.com", "x.com")):
        return ""
    parts = [part for part in parsed.path.split("/") if part]
    if parts:
        return parts[0]
    return ""


def init_account(cycle, user_id_str, username, handle):
    return {
        "cycle": cycle,
        "user_id_str": user_id_str,
        "username": username,
        "handle": handle,
        "fraud_tweets": 0,
        "fraud_retweets": 0,
        "fraud_likes": 0,
        "fraud_replies": 0,
        "fraud_quotes": 0,
        "first_date": "",
        "last_date": "",
        "representative_engagement": -1,
        "representative_url": "",
        "representative_tweet_text": "",
    }


def update_account(account, tweet):
    date_value = str(tweet.get("date", ""))
    retweets = account_safe_int(tweet.get("retweet_count"))
    likes = account_safe_int(tweet.get("like_count"))
    replies = account_safe_int(tweet.get("reply_count"))
    quotes = account_safe_int(tweet.get("quote_count"))
    engagement = retweets + likes + replies + quotes

    account["fraud_tweets"] += 1
    account["fraud_retweets"] += retweets
    account["fraud_likes"] += likes
    account["fraud_replies"] += replies
    account["fraud_quotes"] += quotes
    if date_value and (not account["first_date"] or date_value < account["first_date"]):
        account["first_date"] = date_value
    if date_value and (not account["last_date"] or date_value > account["last_date"]):
        account["last_date"] = date_value
    if engagement > account["representative_engagement"]:
        account["representative_engagement"] = engagement
        account["representative_url"] = tweet.get("url", "")
        account["representative_tweet_text"] = tweet.get("tweet_text", "")


def load_processed_analysis_window(processed_dir, cycle):
    summary_path = processed_dir / f"summary_{cycle}.json"
    if not summary_path.exists():
        return None, None
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    window = summary.get("analysis_window", {})
    return window.get("start"), window.get("end")


def summarize_account_cycle(processed_dir, cycle):
    path = processed_dir / f"tweets_election_integrity_{cycle}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing processed JSONL input: {path}")
    window_start, window_end = load_processed_analysis_window(processed_dir, cycle)

    accounts = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            tweet = json.loads(line)
            if tweet.get("match_reason") != "strong_text_match":
                continue
            tweet_date = str(tweet.get("date", "") or "")
            if window_start and tweet_date and tweet_date < window_start:
                continue
            if window_end and tweet_date and tweet_date > window_end:
                continue
            user_id_str = str(tweet.get("user_id_str", "") or "")
            username = str(tweet.get("username", "") or "")
            handle = extract_handle(tweet.get("url", ""))
            if handle and username and handle.lower() != username.lower():
                handle = ""
            key = user_id_str or f"missing_user_id::{username or handle}"
            if key not in accounts:
                accounts[key] = init_account(cycle, user_id_str, username, handle)
            else:
                if username and not accounts[key]["username"]:
                    accounts[key]["username"] = username
                if handle and not accounts[key]["handle"]:
                    accounts[key]["handle"] = handle
            update_account(accounts[key], tweet)
    return list(accounts.values())


def add_attention_elite_flags(accounts):
    df = pd.DataFrame(accounts)
    if df.empty:
        return df

    df["attention_elite"] = 0
    for cycle, group in df.groupby("cycle"):
        cycle_index = group.index
        elite_indexes = set()
        for metric in ACCOUNT_METRICS:
            if group[metric].sum() <= 0:
                continue
            cutoff = group[metric].quantile(0.99)
            if cutoff <= 0:
                continue
            elite_indexes.update(group[group[metric] >= cutoff].index)
        if elite_indexes:
            df.loc[list(elite_indexes), "attention_elite"] = 1
        df.loc[cycle_index, "attention_elite_cutoff_note"] = "Top 1% within cycle by fraud tweets, fraud retweets, or fraud likes."
    df["attention_status"] = df["attention_elite"].map({1: "attention_elite", 0: "not_attention_elite"})
    return df.drop(columns=["representative_engagement"])


def write_attention_summaries(account_df, processed_dir):
    account_path = processed_dir / "account_fraud_summary.csv"
    account_df.to_csv(account_path, index=False)

    summary = (
        account_df.groupby(["cycle", "attention_status"], as_index=False)
        .agg(
            accounts=("user_id_str", "count"),
            fraud_tweets=("fraud_tweets", "sum"),
            fraud_retweets=("fraud_retweets", "sum"),
            fraud_likes=("fraud_likes", "sum"),
            fraud_replies=("fraud_replies", "sum"),
            fraud_quotes=("fraud_quotes", "sum"),
        )
        .sort_values(["cycle", "attention_status"])
    )
    totals = summary.groupby("cycle")[["accounts", "fraud_tweets", "fraud_retweets", "fraud_likes", "fraud_replies", "fraud_quotes"]].transform("sum")
    for column in ["accounts", "fraud_tweets", "fraud_retweets", "fraud_likes", "fraud_replies", "fraud_quotes"]:
        summary[f"share_of_cycle_{column}"] = summary[column] / totals[column].replace(0, pd.NA)
    summary_path = processed_dir / "account_attention_elite_summary.csv"
    summary.to_csv(summary_path, index=False)

    by_cycle_rows = []
    for cycle, group in account_df.groupby("cycle"):
        elites = group[group["attention_elite"] == 1]
        by_cycle_rows.append(
            {
                "cycle": cycle,
                "total_accounts": len(group),
                "attention_elite_accounts": len(elites),
                "attention_elite_share_of_accounts": safe_share(len(elites), len(group)),
                "attention_elite_fraud_tweets": elites["fraud_tweets"].sum(),
                "attention_elite_share_of_fraud_tweets": safe_share(elites["fraud_tweets"].sum(), group["fraud_tweets"].sum()),
                "attention_elite_fraud_retweets": elites["fraud_retweets"].sum(),
                "attention_elite_share_of_fraud_retweets": safe_share(elites["fraud_retweets"].sum(), group["fraud_retweets"].sum()),
                "attention_elite_fraud_likes": elites["fraud_likes"].sum(),
                "attention_elite_share_of_fraud_likes": safe_share(elites["fraud_likes"].sum(), group["fraud_likes"].sum()),
            }
        )
    by_cycle_path = processed_dir / "account_attention_elite_by_cycle.csv"
    pd.DataFrame(by_cycle_rows).to_csv(by_cycle_path, index=False)
    return account_path, summary_path, by_cycle_path


def write_account_overlap(account_df, processed_dir):
    elite_sets = {}
    for cycle, group in account_df.groupby("cycle"):
        elites = group[(group["attention_elite"] == 1) & (group["user_id_str"].astype(str) != "")]
        elite_sets[cycle] = set(elites["user_id_str"].astype(str))
    overlap = elite_sets.get(2020, set()) & elite_sets.get(2024, set())
    path = processed_dir / "account_attention_elite_overlap.csv"
    pd.DataFrame(
        [
            {
                "metric": "attention_elite_account_overlap_2020_to_2024",
                "value": safe_share(len(overlap), len(elite_sets.get(2020, set()))) if elite_sets.get(2020) else 0,
                "numerator": len(overlap),
                "denominator": len(elite_sets.get(2020, set())),
                "interpretation": "Share of 2020 attention-elite fraud accounts that also appear as 2024 attention-elite fraud accounts.",
            }
        ]
    ).to_csv(path, index=False)
    return path


def write_account_coverage_summary(account_df, processed_dir):
    comparison_path = processed_dir / "election_fraud_salience_comparison_cross_cycle.csv"
    if not comparison_path.exists():
        return None
    comparison = pd.read_csv(comparison_path)
    fraud_totals = comparison[comparison["category"] == "explicit_fraud_claims"][
        ["cycle", "total_tweets", "total_retweets", "total_likes"]
    ].rename(
        columns={
            "total_tweets": "aggregate_fraud_tweets",
            "total_retweets": "aggregate_fraud_retweets",
            "total_likes": "aggregate_fraud_likes",
        }
    )
    account_totals = (
        account_df.groupby("cycle", as_index=False)
        .agg(
            account_attributed_fraud_tweets=("fraud_tweets", "sum"),
            account_attributed_fraud_retweets=("fraud_retweets", "sum"),
            account_attributed_fraud_likes=("fraud_likes", "sum"),
        )
    )
    coverage = fraud_totals.merge(account_totals, on="cycle", how="left")
    for metric in ("tweets", "retweets", "likes"):
        coverage[f"account_attributed_{metric}_coverage"] = coverage[f"account_attributed_fraud_{metric}"] / coverage[
            f"aggregate_fraud_{metric}"
        ].replace(0, pd.NA)
    path = processed_dir / "account_coverage_summary.csv"
    coverage.to_csv(path, index=False)
    return path


def write_account_coding_sheet(account_df, processed_dir, top_n):
    top_accounts = (
        account_df.sort_values(
            ["cycle", "attention_elite", "fraud_retweets", "fraud_likes", "fraud_tweets"],
            ascending=[True, False, False, False, False],
        )
        .groupby("cycle")
        .head(top_n)
        .copy()
    )
    top_accounts["institutional_account_type"] = ""
    top_accounts["account_type_notes"] = ""
    coding_path = processed_dir / "account_classification_coding_sheet.csv"
    top_accounts[list(ACCOUNT_CODING_COLUMNS)].to_csv(coding_path, index=False, quoting=csv.QUOTE_MINIMAL)

    codebook_path = processed_dir / "account_classification_codebook.md"
    codebook_path.write_text(
        """# Account Classification Codebook

Code only the `institutional_account_type` and `account_type_notes` columns.

Use one of these labels:

- `political_elite`: elected official, candidate, campaign, party committee, or senior government political actor.
- `media_elite`: journalist, news organization, pundit, or political media personality.
- `institutional_actor`: election office, court, watchdog, fact-checker, civic NGO, public agency, or official institutional account.
- `movement_activist_elite`: advocacy group, movement influencer, organizer, or high-profile activist account.
- `ordinary_user`: account that is not institutional, media, political, or movement elite.
- `unclear`: insufficient information to classify.

Do not infer ordinary-user status merely because the account is not famous. Use `unclear` when evidence is insufficient.
""",
        encoding="utf-8",
    )
    return coding_path, codebook_path


def write_account_summaries(processed_dir, top_n):
    accounts = []
    for cycle in (2020, 2024):
        accounts.extend(summarize_account_cycle(processed_dir, cycle))
    account_df = add_attention_elite_flags(accounts)

    output_paths = []
    output_paths.extend(write_attention_summaries(account_df, processed_dir))
    output_paths.append(write_account_overlap(account_df, processed_dir))
    coverage_path = write_account_coverage_summary(account_df, processed_dir)
    if coverage_path is not None:
        output_paths.append(coverage_path)
    output_paths.extend(write_account_coding_sheet(account_df, processed_dir, top_n))
    return output_paths


def summarize_completed_account_labels(processed_dir):
    coding_sheet = processed_dir / "account_classification_coding_sheet.csv"
    coded = pd.read_csv(coding_sheet)
    coded["institutional_account_type"] = coded["institutional_account_type"].fillna("").str.strip()
    completed = coded[coded["institutional_account_type"] != ""].copy()
    if completed.empty:
        return []

    type_summary = (
        completed.groupby(["cycle", "institutional_account_type"], as_index=False)
        .agg(
            accounts=("user_id_str", "count"),
            fraud_tweets=("fraud_tweets", "sum"),
            fraud_retweets=("fraud_retweets", "sum"),
            fraud_likes=("fraud_likes", "sum"),
        )
        .sort_values(["cycle", "institutional_account_type"])
    )
    type_path = processed_dir / "account_type_summary.csv"
    type_summary.to_csv(type_path, index=False)

    engagement_summary = (
        completed.groupby(["cycle", "institutional_account_type", "attention_status"], as_index=False)
        .agg(
            accounts=("user_id_str", "count"),
            fraud_tweets=("fraud_tweets", "sum"),
            fraud_retweets=("fraud_retweets", "sum"),
            fraud_likes=("fraud_likes", "sum"),
        )
        .sort_values(["cycle", "institutional_account_type", "attention_status"])
    )
    engagement_path = processed_dir / "account_type_engagement_summary.csv"
    engagement_summary.to_csv(engagement_path, index=False)
    return [type_path, engagement_path]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the cross-cycle election-fraud tweet processing pipeline.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project folder containing this pipeline. Defaults to the parent folder of analysis/.",
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Workspace root. Defaults to the workspace parent above rawdata/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for generated files. Defaults to <project-root>/processed.",
    )
    parser.add_argument(
        "--cycles",
        default=os.environ.get("ELECTION_CYCLES"),
        help="Comma-separated cycles to run, for example 2020,2024. Also available as ELECTION_CYCLES.",
    )
    parser.add_argument(
        "--raw-2020-root",
        type=Path,
        default=None,
        help="Override the 2020 hydrated JSONL archive root. Also available as ELECTION_RAW_ROOT_2020.",
    )
    parser.add_argument(
        "--raw-2024-root",
        type=Path,
        default=None,
        help="Override the 2024 USC X archive root. Also available as ELECTION_RAW_ROOT_2024.",
    )
    parser.add_argument(
        "--skip-integrity-jsonl",
        action="store_true",
        help="Do not materialize tweets_election_integrity_<cycle>.jsonl. Equivalent to ELECTION_WRITE_INTEGRITY_JSONL=0.",
    )
    parser.add_argument("--make-validation-sample", action="store_true", help="Create classifier_validation_sample.csv from processed JSONL files.")
    parser.add_argument("--summarize-validation-labels", action="store_true", help="Summarize completed labels in classifier_validation_sample.csv.")
    parser.add_argument("--validation-sample-size", type=int, default=100, help="Records sampled per cycle and match_reason stratum.")
    parser.add_argument("--validation-seed", type=int, default=20260704, help="Random seed for validation sampling.")
    parser.add_argument("--make-account-summaries", action="store_true", help="Create account-level fraud summaries from processed JSONL files.")
    parser.add_argument("--summarize-account-labels", action="store_true", help="Summarize completed account labels in account_classification_coding_sheet.csv.")
    parser.add_argument("--account-coding-top-n", type=int, default=250, help="Top accounts per cycle to include in the account coding sheet.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = args.project_root.resolve()
    workspace_root = args.workspace_root.resolve() if args.workspace_root else repo_root.parents[2]
    output_dir = args.output_dir.resolve() if args.output_dir else repo_root / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.make_validation_sample:
        paths = write_validation_sample(output_dir, args.validation_sample_size, args.validation_seed)
        print("Saved validation sample:")
        for path in paths:
            print(f"- {path}")
        sys.exit(0)

    if args.summarize_validation_labels:
        paths = summarize_completed_validation_labels(output_dir)
        print("Saved validation diagnostics:")
        for path in paths:
            print(f"- {path}")
        sys.exit(0)

    if args.make_account_summaries:
        paths = write_account_summaries(output_dir, args.account_coding_top_n)
        print("Saved account analysis outputs:")
        for path in paths:
            print(f"- {path}")
        sys.exit(0)

    if args.summarize_account_labels:
        paths = summarize_completed_account_labels(output_dir)
        if paths:
            print("Saved completed account-type summaries:")
            for path in paths:
                print(f"- {path}")
        else:
            print(f"No completed account labels found in {output_dir / 'account_classification_coding_sheet.csv'}")
        sys.exit(0)

    if args.cycles:
        os.environ["ELECTION_CYCLES"] = args.cycles
    if args.skip_integrity_jsonl:
        os.environ["ELECTION_WRITE_INTEGRITY_JSONL"] = "0"
    run_cross_cycle_pipeline(
        repo_root=repo_root,
        workspace_root=workspace_root,
        output_dir=output_dir,
        raw_2020_root=args.raw_2020_root,
        raw_2024_root=args.raw_2024_root,
    )

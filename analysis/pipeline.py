"""Corrected (v2) cross-cycle pipeline for election-fraud discourse.

The v1 aggregate pipeline in processing.py summed engagement over every record.
In the 2020 archive most records are retweets that carry the retweeted original's
cumulative counts, and the 2024 archive repeats some posts across collection
chunks. v2 therefore works at the post level:

  extract    stream raw archives file by file, keep *original* election posts in
             the election-centred window (retweets are counted, not kept), and
             write one parquet file per raw file (checkpointed).
  aggregate  deduplicate posts by tweet ID (keeping the latest snapshot) and write
             the manuscript tables to analysis/processed/.
  samples    draw the validation sample and account-coding sheet from the
             deduplicated posts.

Classification rules, claim families, and record normalization are imported
from processing.py so both pipelines share one definition.

Run from the project root:
    python analysis/pipeline.py extract --cycles 2024 --workers 6
    python analysis/pipeline.py extract --cycles 2020 --workers 8 --stage-dir analysis/processed/_stage
    python analysis/pipeline.py aggregate
    python analysis/pipeline.py samples
"""

import argparse
import csv
import gzip
import json
import math
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import processing as P  # noqa: E402

try:
    import ujson as fast_json
except ImportError:
    fast_json = json

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

CODES_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODES_DIR.parent
# Large intermediate files (post-level extracts, account table) live in local/
# at the project root, which is git-ignored.
LOCAL_DIR = PROJECT_ROOT / "local"
RESEARCH_ROOT = PROJECT_ROOT.parent

CYCLES = {
    2020: {
        "source_kind": "jsonl_gz",
        "raw_root": Path(os.environ.get("ELECTION_RAW_ROOT_2020", "D:/Twitter/US-Elections-2020")),
        "glob": "20*/*.jsonl.gz",
        "election_day": date(2020, 11, 3),
        "window_start": date(2020, 10, 4),
        "window_end": date(2021, 1, 2),
    },
    2024: {
        "source_kind": "csv_gz",
        "raw_root": Path(
            os.environ.get(
                "ELECTION_RAW_ROOT_2024",
                RESEARCH_ROOT / "rawdata" / "us_election_tweets_2024" / "rawdata" / "x-24-us-election",
            )
        ),
        "glob": "part_*/*.csv.gz",
        "election_day": date(2024, 11, 5),
        "window_start": date(2024, 10, 6),
        "window_end": date(2024, 11, 30),
    },
}
MATCHED_POST_DAYS = 25  # the 2024 archive ends at T+25
MIN_DAILY_POSTS = 1000  # days below this many original election posts count as thinly covered
FRAUD_HASHTAG_TERMS = r"(?:^|\|)(?:electionfraud|voterfraud|stopthesteal)(?:\||$)"
BOOTSTRAP_REPS = 200
FILE_NAME_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})-\d{2}\.jsonl\.gz$")
PREFILTER = re.compile(
    "|".join(
        [P.ELECTION_ANCHOR_REGEX.pattern]
        + [p.pattern for p in P.STRONG_PATTERNS.values()]
        + [p.pattern for p in P.BROAD_PATTERNS.values()]
        + [p.pattern for p in P.METADATA_PATTERNS.values()]
        + [p.pattern for p in P.COUNTER_NARRATIVE_PATTERNS.values()]
    ),
    re.IGNORECASE,
)
DETAIL_CATEGORIES = {"fraud", "integrity"}


# ---------------------------------------------------------------------------
# Stage 1: extraction
# ---------------------------------------------------------------------------


def select_files(cycle):
    config = CYCLES[cycle]
    files = sorted(config["raw_root"].glob(config["glob"]))
    if cycle == 2020:
        lo = (config["window_start"] - timedelta(days=1)).isoformat()
        hi = (config["window_end"] + timedelta(days=1)).isoformat()
        kept = []
        for path in files:
            match = FILE_NAME_DATE.search(path.name)
            if match and lo <= match.group(1) <= hi:
                kept.append(path)
        return kept
    # 2024 chunks are named by collection month; only September onwards can hold
    # posts from the 6 Oct - 30 Nov window.
    return [p for p in files if re.match(r"(september|october|octobergap|november)_", p.name)]


def build_row(cycle, record, classification):
    reason = classification["match_reason"]
    if reason == "strong_text_match":
        category = "fraud"
    elif reason is not None:
        category = "integrity"
    else:
        category = "election"
    text_basis = " ".join(filter(None, [record["tweet_text"], record["hashtags_text"], record["metadata_text"]]))
    strong = classification["bucket_terms"]["strong"]
    broad = classification["bucket_terms"]["broad"]
    metadata = classification["bucket_terms"]["metadata"]
    detailed = category in DETAIL_CATEGORIES or bool(classification["counter_terms"])
    return {
        "cycle": cycle,
        "id": record["id"],
        "date": record["date"],
        "user_id": record["user_id_str"],
        "category": category,
        "match_reason": reason or "",
        "anchor": bool(classification["anchor_hit"]),
        "family": P.classify_claim_family(text_basis) if category == "fraud" else "",
        "strong_terms": "|".join(strong),
        "broad_terms": "|".join(broad),
        "metadata_terms": "|".join(metadata),
        "specific_allegation": bool(set(strong) & P.SPECIFIC_ALLEGATION_TERMS),
        "counter_terms": "|".join(classification["counter_terms"]),
        "retweets": float(record["retweet_count"]),
        "likes": float(record["like_count"]),
        "replies": float(record["reply_count"]),
        "quotes": float(record["quote_count"]),
        "is_reply": bool(record.get("is_reply")),
        "is_quote": bool(record.get("is_quote")),
        "handle": record["username"] if detailed else "",
        "display_name": record.get("display_name", "") if detailed else "",
        "user_description": (record.get("user_description") or "")[:300] if detailed else "",
        "followers": float(record.get("followers_count") or 0.0) if detailed else math.nan,
        "verified": bool(record.get("verified")) if detailed else False,
        "text": record["tweet_text"] if detailed else "",
        "hashtags": record["hashtags_text"].lower() if detailed else "",
        "url": record["url"] if detailed else "",
    }


def iter_2020(path, stats):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            stats["lines"] += 1
            # Cheap retweet test before JSON parsing; ~2/3 of records are retweets.
            if '"retweeted_status"' in line:
                stats["retweets"] += 1
                continue
            try:
                obj = fast_json.loads(line)
            except (ValueError, json.JSONDecodeError):
                stats["malformed"] += 1
                continue
            if obj.get("retweeted_status"):
                stats["retweets"] += 1
                continue
            record = P.normalize_2020_obj(obj)
            if record is not None:
                yield record


def iter_2024(path, stats):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stats["lines"] += 1
            text = row.get("text") or row.get("rawContent") or ""
            if text.startswith("RT @") or row.get("retweetedTweetID") not in (None, "", "nan", "None"):
                stats["retweets"] += 1
                continue
            if not row.get("id") or row.get("id") in ("nan", "None"):
                stats["no_id_or_ad"] += 1
                continue
            probe = " ".join([text, row.get("hashtags") or "", row.get("links") or "", row.get("media") or ""])
            if not PREFILTER.search(probe):
                stats["prefilter_rejected"] += 1
                day = P.safe_date(row.get("date"))
                if day is not None and CYCLES[2024]["window_start"] <= day <= CYCLES[2024]["window_end"]:
                    stats["in_window_originals"] += 1
                continue
            record = P.normalize_2024_row(row)
            if record is not None:
                yield record


def output_stem(path):
    return f"{path.parent.name}__{path.name.split('.')[0]}"


def extract_file(cycle, path_str, out_dir_str, read_path_str=None):
    """Extract one raw file; `read_path_str` points at a staged local copy if any."""
    path = Path(path_str)
    out_dir = Path(out_dir_str)
    stem = output_stem(path)
    out_path = out_dir / f"{stem}.parquet"
    stats_path = out_dir / f"{stem}.stats.json"
    if out_path.exists() and stats_path.exists():
        return stem, "skipped"
    read_path = Path(read_path_str) if read_path_str else path
    config = CYCLES[cycle]
    stats = {
        "file": str(path),
        "lines": 0,
        "retweets": 0,
        "malformed": 0,
        "no_id_or_ad": 0,
        "prefilter_rejected": 0,
        "out_of_window": 0,
        "in_window_originals": 0,
        "non_election": 0,
        "election_originals": 0,
    }
    rows = []
    iterator = iter_2020 if config["source_kind"] == "jsonl_gz" else iter_2024
    try:
        for record in iterator(read_path, stats):
            day = P.safe_date(record["date"])
            if day is None or day < config["window_start"] or day > config["window_end"]:
                stats["out_of_window"] += 1
                continue
            stats["in_window_originals"] += 1
            classification = P.classify_record(record)
            if not classification["election_hit"] and not classification["counter_terms"]:
                stats["non_election"] += 1
                continue
            if not classification["election_hit"]:
                # Counter-narrative marker without any election match: keep for the
                # counter-marker count only.
                classification = {**classification, "match_reason": None}
            row = build_row(cycle, record, classification)
            row["in_election"] = bool(classification["election_hit"])
            rows.append(row)
            stats["election_originals"] += int(row["in_election"])
    except (EOFError, OSError, gzip.BadGzipFile) as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
    frame = pd.DataFrame(rows)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    if read_path != path:
        read_path.unlink(missing_ok=True)
    return stem, f"{len(rows):,} rows"


def run_extract(cycles, workers, out_root, stage_dir=None, max_staged=48):
    """Extract every selected file.

    With `stage_dir`, the main process copies raw files one at a time to local
    disk before handing them to workers. Concurrent reads from a single spinning
    disk thrash (the 2020 archive dropped to ~7 MB/s with 18 readers versus
    ~70 MB/s for one sequential reader).
    """
    for cycle in cycles:
        out_dir = LOCAL_DIR / "posts" / str(cycle)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = select_files(cycle)
        pending_files = [f for f in files if not (out_dir / f"{output_stem(f)}.stats.json").exists()]
        print(
            f"[{datetime.now():%H:%M:%S}] cycle {cycle}: {len(files):,} files ({len(files) - len(pending_files):,} done), "
            f"{workers} workers, staging={'on' if stage_dir else 'off'}",
            flush=True,
        )
        done = len(files) - len(pending_files)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {}

            def report(future):
                nonlocal done
                stem, message = future.result()
                done += 1
                if done % 25 == 0 or done == len(files):
                    print(f"[{datetime.now():%H:%M:%S}] cycle {cycle}: {done}/{len(files)} ({stem}: {message})", flush=True)

            if stage_dir is None:
                futures = {pool.submit(extract_file, cycle, str(f), str(out_dir)): f for f in pending_files}
                for future in as_completed(futures):
                    report(future)
                continue
            stage = Path(stage_dir) / str(cycle)
            stage.mkdir(parents=True, exist_ok=True)
            in_flight = set()
            for path in pending_files:
                while len(in_flight) >= max_staged:
                    finished = next(as_completed(in_flight))
                    in_flight.discard(finished)
                    report(finished)
                staged = stage / f"{output_stem(path)}.jsonl.gz"
                shutil.copyfile(path, staged)
                in_flight.add(pool.submit(extract_file, cycle, str(path), str(out_dir), str(staged)))
            for future in as_completed(in_flight):
                report(future)


# ---------------------------------------------------------------------------
# Stage 2: aggregation
# ---------------------------------------------------------------------------

METRICS = ["retweets", "likes", "replies", "quotes"]


def load_posts(out_root, cycle):
    post_dir = LOCAL_DIR / "posts" / str(cycle)
    frames = [pd.read_parquet(p) for p in sorted(post_dir.glob("*.parquet"))]
    frames = [f for f in frames if not f.empty]
    posts = pd.concat(frames, ignore_index=True)
    stats = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(post_dir.glob("*.stats.json"))]
    raw_rows = len(posts)
    posts["_engagement"] = posts["retweets"].fillna(0) + posts["likes"].fillna(0)
    # Keep the latest snapshot of each post: engagement counts only grow, so the
    # maximum is the most recent observation.
    posts = posts.sort_values(["id", "_engagement"]).drop_duplicates("id", keep="last").drop(columns="_engagement")
    posts = posts.reset_index(drop=True)
    return posts, stats, raw_rows


def add_periods(posts, cycle):
    election_day = CYCLES[cycle]["election_day"]
    days = (pd.to_datetime(posts["date"]) - pd.Timestamp(election_day)).dt.days
    posts["days_since_election"] = days
    posts["period"] = np.where(days < 0, "pre_election", "post_election")
    posts["matched_window"] = days <= MATCHED_POST_DAYS
    posts["week"] = (pd.to_datetime(posts["date"]) - pd.to_timedelta(pd.to_datetime(posts["date"]).dt.weekday, unit="D")).dt.date.astype(str)
    return posts


def salience_row(frame, fraud_mask, label, cycle, extra=None):
    election = frame
    fraud = frame[fraud_mask]
    row = {"cycle": cycle, "subset": label, "election_posts": len(election), "fraud_posts": len(fraud)}
    row["fraud_share_posts"] = len(fraud) / len(election) if len(election) else math.nan
    for metric in METRICS:
        total = election[metric].sum(min_count=1)
        part = fraud[metric].sum(min_count=1)
        share = part / total if total and not pd.isna(total) else math.nan
        row[f"fraud_{metric}"] = part
        row[f"election_{metric}"] = total
        row[f"fraud_share_{metric}"] = share
        row[f"salience_ratio_{metric}"] = share / row["fraud_share_posts"] if row["fraud_share_posts"] else math.nan
    if extra:
        row.update(extra)
    return row


def posts_to_half(values):
    ordered = np.sort(np.asarray(values, dtype=float))[::-1]
    total = ordered.sum()
    if total <= 0:
        return math.nan
    return int(np.searchsorted(np.cumsum(ordered), total * 0.5) + 1)


def gini(values):
    x = np.sort(np.asarray(values, dtype=float))
    if x.sum() <= 0 or len(x) == 0:
        return math.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def bootstrap_salience(frame, fraud_mask, cycle, label, reps=BOOTSTRAP_REPS, seed=20260924):
    """Poisson bootstrap over posts: 95% intervals for the fraud share of posts and salience ratios."""
    rng = np.random.default_rng(seed)
    is_fraud = fraud_mask.to_numpy(dtype=bool)
    values = {m: frame[m].fillna(0).to_numpy(dtype=float) for m in ("retweets", "likes")}
    draws = {"fraud_share_posts": [], **{f"salience_ratio_{m}": [] for m in values}}
    for _ in range(reps):
        w = rng.poisson(1.0, len(frame)).astype(float)
        wf = w * is_fraud
        share = wf.sum() / w.sum()
        draws["fraud_share_posts"].append(share)
        for m, v in values.items():
            draws[f"salience_ratio_{m}"].append((wf @ v) / (w @ v) / share)
    point = salience_row(frame, fraud_mask, label, cycle)
    return [
        {"cycle": cycle, "subset": label, "statistic": stat, "estimate": point[stat],
         "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)), "reps": reps}
        for stat, d in draws.items()
    ]


def run_aggregate(out_root):
    tables = out_root
    tables.mkdir(parents=True, exist_ok=True)
    cycle_posts = {}
    coverage_rows = []
    for cycle in (2020, 2024):
        posts, stats, raw_rows = load_posts(out_root, cycle)
        posts = add_periods(posts, cycle)
        counter_only = posts[~posts["in_election"]]
        posts_election = posts[posts["in_election"]].copy()
        cycle_posts[cycle] = (posts_election, counter_only)
        totals = pd.DataFrame(stats).drop(columns=["file"]).select_dtypes("number").sum()
        errors = [s for s in stats if s.get("error")]
        coverage_rows.append(
            {
                "cycle": cycle,
                "files_processed": len(stats),
                "files_with_read_errors": len(errors),
                "raw_records_read": int(totals.get("lines", 0)),
                "retweets_excluded": int(totals.get("retweets", 0)),
                "retweet_share_of_records": totals.get("retweets", 0) / totals.get("lines", 1),
                "in_window_original_posts": int(totals.get("in_window_originals", 0)),
                "election_post_rows_before_dedup": int((raw_rows - len(counter_only)) if raw_rows else 0),
                "election_posts_after_dedup": len(posts_election),
                "duplicate_rows_removed": int(raw_rows - len(posts)),
                "days_observed": posts_election["date"].nunique(),
                "window_start": CYCLES[cycle]["window_start"].isoformat(),
                "window_end": CYCLES[cycle]["window_end"].isoformat(),
                "first_day_observed": posts_election["date"].min(),
                "last_day_observed": posts_election["date"].max(),
            }
        )
        expected = pd.date_range(CYCLES[cycle]["window_start"], CYCLES[cycle]["window_end"]).strftime("%Y-%m-%d")
        missing = sorted(set(expected) - set(posts_election["date"].unique()))
        coverage_rows[-1]["missing_days"] = ";".join(missing)
    pd.DataFrame(coverage_rows).to_csv(tables / "coverage.csv", index=False)

    salience_rows, prevalence_rows, family_rows, concentration_rows = [], [], [], []
    top_rows, weekly_rows, account_rows, term_rows, daily_rows = [], [], [], [], []
    bootstrap_rows = []
    for cycle, (posts, counter_only) in cycle_posts.items():
        fraud_mask = posts["category"] == "fraud"
        # Prevalence by category and window.
        for window_label, frame in [("full_window", posts), ("matched_T-30_T+25", posts[posts["matched_window"]])]:
            for period, sub in [("all", frame)] + [(p, frame[frame["period"] == p]) for p in ("pre_election", "post_election")]:
                n = len(sub)
                counts = sub["category"].value_counts()
                prevalence_rows.append(
                    {
                        "cycle": cycle,
                        "window": window_label,
                        "period": period,
                        "election_posts": n,
                        "fraud_posts": int(counts.get("fraud", 0)),
                        "integrity_posts": int(counts.get("integrity", 0)),
                        "fraud_share": counts.get("fraud", 0) / n if n else math.nan,
                        "integrity_share": counts.get("integrity", 0) / n if n else math.nan,
                        "counter_marker_posts": int((sub["counter_terms"] != "").sum()),
                    }
                )
                salience_rows.append(salience_row(sub, sub["category"] == "fraud", f"{window_label}|{period}", cycle))
        # Robustness: outliers, term sets, denominators.
        fraud_posts = posts[fraud_mask]
        for k in (1, 10, 100):
            for metric in ("retweets", "likes"):
                drop_ids = set(fraud_posts.nlargest(k, metric)["id"])
                sub = posts[~posts["id"].isin(drop_ids)]
                salience_rows.append(
                    salience_row(sub, sub["category"] == "fraud", f"robust|exclude_top{k}_fraud_by_{metric}", cycle)
                )
            drop_all = set(posts.nlargest(k, "retweets")["id"]) | set(posts.nlargest(k, "likes")["id"])
            sub = posts[~posts["id"].isin(drop_all)]
            salience_rows.append(salience_row(sub, sub["category"] == "fraud", f"robust|exclude_top{k}_election_posts", cycle))
        salience_rows.append(salience_row(posts, fraud_mask & posts["specific_allegation"], "robust|specific_allegation_terms", cycle))
        anchor = posts[posts["anchor"]]
        salience_rows.append(salience_row(anchor, anchor["category"] == "fraud", "robust|anchor_only_denominator", cycle))
        no_reply = posts[~posts["is_reply"]]
        salience_rows.append(salience_row(no_reply, no_reply["category"] == "fraud", "robust|excluding_replies", cycle))
        # Only days with adequate archive coverage (the 2024 archive is thin on 16 of 54 days).
        daily_n = posts.groupby("date")["id"].transform("size")
        covered = posts[daily_n >= MIN_DAILY_POSTS]
        for period, sub in [("all", covered)] + [(p, covered[covered["period"] == p]) for p in ("pre_election", "post_election")]:
            salience_rows.append(salience_row(sub, sub["category"] == "fraud", f"robust|covered_days_only|{period}", cycle,
                                              extra={"days": sub["date"].nunique()}))
        # Count hashtag-only fraud claims (#StopTheSteal, #VoterFraud, #ElectionFraud) as explicit fraud.
        hashtag_fraud = (posts["category"] == "integrity") & posts["metadata_terms"].str.contains(FRAUD_HASHTAG_TERMS, regex=True)
        salience_rows.append(salience_row(posts, fraud_mask | hashtag_fraud, "robust|fraud_incl_fraud_hashtags", cycle))
        for label, sub in [("full_window|all", posts), ("covered_days_only|all", covered)]:
            bootstrap_rows.extend(bootstrap_salience(sub, sub["category"] == "fraud", cycle, label))
        interference_only = (posts["category"] == "integrity") & (posts["broad_terms"] == "election interference") & (posts["metadata_terms"] == "")
        prevalence_rows.append(
            {
                "cycle": cycle,
                "window": "full_window",
                "period": "robust|integrity_without_election_interference",
                "election_posts": len(posts),
                "fraud_posts": int(fraud_mask.sum()),
                "integrity_posts": int(((posts["category"] == "integrity") & ~interference_only).sum()),
                "fraud_share": fraud_mask.mean(),
                "integrity_share": ((posts["category"] == "integrity") & ~interference_only).mean(),
                "counter_marker_posts": int((posts["counter_terms"] != "").sum()),
            }
        )
        # Concentration of engagement.
        for label, frame in [("fraud_posts", fraud_posts), ("all_election_posts", posts)]:
            for metric in ("retweets", "likes"):
                values = frame[metric].fillna(0).values
                total = values.sum()
                ordered = np.sort(values)[::-1]
                concentration_rows.append(
                    {
                        "cycle": cycle,
                        "set": label,
                        "metric": metric,
                        "posts": len(values),
                        "total": total,
                        "top1_share": ordered[:1].sum() / total if total else math.nan,
                        "top10_share": ordered[:10].sum() / total if total else math.nan,
                        "top100_share": ordered[:100].sum() / total if total else math.nan,
                        "top1pct_share": ordered[: max(1, len(values) // 100)].sum() / total if total else math.nan,
                        "posts_to_50pct": posts_to_half(values),
                        "zero_share": float((values == 0).mean()) if len(values) else math.nan,
                        "gini": gini(values),
                    }
                )
        # Claim families.
        fraud_rt = fraud_posts["retweets"].sum()
        fraud_like = fraud_posts["likes"].sum()
        top10_ids = set(fraud_posts.nlargest(10, "retweets")["id"]) | set(fraud_posts.nlargest(10, "likes")["id"])
        trimmed = fraud_posts[~fraud_posts["id"].isin(top10_ids)]
        for family, sub in fraud_posts.groupby("family"):
            sub_trim = trimmed[trimmed["family"] == family]
            family_rows.append(
                {
                    "cycle": cycle,
                    "claim_family": family,
                    "posts": len(sub),
                    "share_of_fraud_posts": len(sub) / len(fraud_posts),
                    "retweets": sub["retweets"].sum(),
                    "share_of_fraud_retweets": sub["retweets"].sum() / fraud_rt if fraud_rt else math.nan,
                    "likes": sub["likes"].sum(),
                    "share_of_fraud_likes": sub["likes"].sum() / fraud_like if fraud_like else math.nan,
                    "share_of_fraud_retweets_excl_top10": sub_trim["retweets"].sum() / trimmed["retweets"].sum() if trimmed["retweets"].sum() else math.nan,
                    "share_of_fraud_likes_excl_top10": sub_trim["likes"].sum() / trimmed["likes"].sum() if trimmed["likes"].sum() else math.nan,
                    "posts_to_50pct_of_family_retweets": posts_to_half(sub["retweets"].fillna(0).values),
                    "truth_status": P.TRUTH_BENCHMARK.get(family, P.TRUTH_BENCHMARK["other_explicit_fraud"])["truth_status"],
                }
            )
        # Term totals.
        for column, bucket in [("strong_terms", "strong"), ("broad_terms", "broad"), ("metadata_terms", "metadata"), ("counter_terms", "counter")]:
            source = posts if column != "counter_terms" else pd.concat([posts, counter_only])
            exploded = source[column][source[column] != ""].str.split("|").explode()
            for term, count in exploded.value_counts().items():
                term_rows.append({"cycle": cycle, "bucket": bucket, "term": term, "posts": int(count)})
        # Top fraud posts (for stance and actor coding).
        top = pd.concat([fraud_posts.nlargest(60, "retweets"), fraud_posts.nlargest(60, "likes")]).drop_duplicates("id")
        top = top.sort_values("retweets", ascending=False)
        top["share_of_fraud_retweets"] = top["retweets"] / fraud_rt if fraud_rt else math.nan
        top["share_of_fraud_likes"] = top["likes"] / fraud_like if fraud_like else math.nan
        top_rows.append(top)
        # Weekly series.
        weekly = posts.groupby("week").agg(
            election_posts=("id", "size"),
            election_retweets=("retweets", "sum"),
            election_likes=("likes", "sum"),
        )
        weekly_f = fraud_posts.groupby("week").agg(fraud_posts=("id", "size"), fraud_retweets=("retweets", "sum"), fraud_likes=("likes", "sum"))
        weekly = weekly.join(weekly_f, how="left").fillna(0).reset_index()
        weekly["cycle"] = cycle
        for metric in ("posts", "retweets", "likes"):
            weekly[f"fraud_share_{metric}"] = weekly[f"fraud_{metric}"] / weekly[f"election_{metric}"].replace(0, np.nan)
        weekly["days_from_election_to_week_start"] = (pd.to_datetime(weekly["week"]) - pd.Timestamp(CYCLES[cycle]["election_day"])).dt.days
        weekly_rows.append(weekly)
        daily = posts.groupby("date").agg(election_posts=("id", "size"), fraud_posts=("category", lambda s: int((s == "fraud").sum())))
        daily_rows.append(daily.reset_index().assign(cycle=cycle))
        # Accounts.
        accounts = (
            fraud_posts[fraud_posts["user_id"] != ""]
            .groupby("user_id")
            .agg(
                handle=("handle", "last"),
                display_name=("display_name", "last"),
                description=("user_description", "last"),
                followers=("followers", "max"),
                verified=("verified", "max"),
                fraud_posts=("id", "size"),
                fraud_retweets=("retweets", "sum"),
                fraud_likes=("likes", "sum"),
                first_date=("date", "min"),
                last_date=("date", "max"),
            )
            .reset_index()
        )
        accounts["cycle"] = cycle
        for metric in ("fraud_posts", "fraud_retweets", "fraud_likes"):
            cutoff = accounts[metric].quantile(0.99)
            accounts[f"top1pct_{metric}"] = (accounts[metric] >= cutoff) & (accounts[metric] > 0)
        accounts["volume_elite"] = accounts["top1pct_fraud_posts"]
        accounts["attention_elite"] = accounts["top1pct_fraud_retweets"] | accounts["top1pct_fraud_likes"]
        account_rows.append(accounts)

    salience = pd.DataFrame(salience_rows)
    salience.to_csv(tables / "salience.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(tables / "bootstrap_ci.csv", index=False)
    pd.DataFrame(prevalence_rows).to_csv(tables / "prevalence.csv", index=False)
    pd.DataFrame(family_rows).sort_values(["cycle", "share_of_fraud_retweets"], ascending=[True, False]).to_csv(
        tables / "claim_families.csv", index=False
    )
    pd.DataFrame(concentration_rows).to_csv(tables / "engagement_concentration.csv", index=False)
    pd.DataFrame(term_rows).to_csv(tables / "term_totals.csv", index=False)
    top_cols = ["cycle", "id", "date", "handle", "display_name", "followers", "verified", "family", "strong_terms", "retweets", "likes",
                "share_of_fraud_retweets", "share_of_fraud_likes", "is_reply", "is_quote", "url", "text"]
    pd.concat(top_rows)[top_cols].to_csv(tables / "top_fraud_posts.csv", index=False)
    pd.concat(weekly_rows).to_csv(tables / "weekly.csv", index=False)
    pd.concat(daily_rows).to_csv(tables / "daily_coverage.csv", index=False)
    accounts_all = pd.concat(account_rows, ignore_index=True)
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    accounts_all.to_parquet(LOCAL_DIR / "fraud_accounts.parquet", index=False)

    # Account concentration summary.
    summary_rows = []
    for cycle, accounts in accounts_all.groupby("cycle"):
        totals = accounts[["fraud_posts", "fraud_retweets", "fraud_likes"]].sum()
        for label in ("volume_elite", "attention_elite"):
            elite = accounts[accounts[label]]
            summary_rows.append(
                {
                    "cycle": cycle,
                    "elite_definition": label,
                    "fraud_accounts": len(accounts),
                    "elite_accounts": len(elite),
                    "elite_share_of_accounts": len(elite) / len(accounts),
                    "elite_share_of_fraud_posts": elite["fraud_posts"].sum() / totals["fraud_posts"],
                    "elite_share_of_fraud_retweets": elite["fraud_retweets"].sum() / totals["fraud_retweets"] if totals["fraud_retweets"] else math.nan,
                    "elite_share_of_fraud_likes": elite["fraud_likes"].sum() / totals["fraud_likes"] if totals["fraud_likes"] else math.nan,
                    "overlap_with_other_elite_set": int((elite["volume_elite"] & elite["attention_elite"]).sum()),
                }
            )
    pd.DataFrame(summary_rows).to_csv(tables / "account_concentration.csv", index=False)

    # Persistence with baselines.
    p20, _ = cycle_posts[2020]
    p24, _ = cycle_posts[2024]
    persistence = []
    fam20 = set(p20.loc[p20["category"] == "fraud", "family"])
    fam24 = set(p24.loc[p24["category"] == "fraud", "family"])
    persistence.append({"metric": "claim_families_present_in_both", "numerator": len(fam20 & fam24), "denominator": len(fam20 | fam24)})
    def top_tags(frame, n):
        tags = frame["hashtags"][frame["hashtags"] != ""].str.split().explode()
        return list(tags.value_counts().head(n).index)
    for n in (50, 100, 200):
        a = set(top_tags(p20[p20["category"] == "fraud"], n))
        b = set(top_tags(p24[p24["category"] == "fraud"], n))
        persistence.append({"metric": f"fraud_hashtag_overlap_top{n}", "numerator": len(a & b), "denominator": n})
        a_i = set(top_tags(p20[p20["category"] == "integrity"], n))
        b_i = set(top_tags(p24[p24["category"] == "integrity"], n))
        persistence.append({"metric": f"integrity_hashtag_overlap_top{n}", "numerator": len(a_i & b_i), "denominator": n})
    users20_fraud = set(p20.loc[(p20["category"] == "fraud") & (p20["user_id"] != ""), "user_id"])
    users24_fraud = set(p24.loc[(p24["category"] == "fraud") & (p24["user_id"] != ""), "user_id"])
    users20_other = set(p20.loc[(p20["category"] == "election") & (p20["user_id"] != ""), "user_id"])
    users24_all = set(p24.loc[p24["user_id"] != "", "user_id"])
    persistence.append({"metric": "fraud_accounts_2020_posting_fraud_2024", "numerator": len(users20_fraud & users24_fraud), "denominator": len(users20_fraud)})
    persistence.append({"metric": "fraud_accounts_2020_posting_any_election_2024", "numerator": len(users20_fraud & users24_all), "denominator": len(users20_fraud)})
    persistence.append({"metric": "baseline_election_only_accounts_2020_posting_any_election_2024", "numerator": len(users20_other & users24_all), "denominator": len(users20_other)})
    acc = accounts_all
    for cycle_a, cycle_b in [(2020, 2024)]:
        a = acc[acc["cycle"] == cycle_a]
        b = acc[acc["cycle"] == cycle_b]
        top_a = set(a.loc[a["fraud_posts"] >= a["fraud_posts"].quantile(0.9), "user_id"])
        top_b = set(b.loc[b["fraud_posts"] >= b["fraud_posts"].quantile(0.9), "user_id"])
        persistence.append({"metric": "top_decile_fraud_accounts_overlap", "numerator": len(top_a & top_b), "denominator": len(top_a)})
        persistence.append({"metric": "top_decile_2020_fraud_accounts_posting_fraud_2024", "numerator": len(top_a & set(b["user_id"])), "denominator": len(top_a)})
        att_a = set(a.loc[a["attention_elite"], "user_id"])
        att_b = set(b.loc[b["attention_elite"], "user_id"])
        persistence.append({"metric": "attention_elite_overlap", "numerator": len(att_a & att_b), "denominator": len(att_a)})
        persistence.append({"metric": "attention_elite_2020_posting_fraud_2024", "numerator": len(att_a & set(b["user_id"])), "denominator": len(att_a)})
    # The same comparisons from the 2024 side, which is less sensitive to the much
    # smaller size of the 2024 archive.
    users20_any = set(p20.loc[p20["user_id"] != "", "user_id"])
    fraud24_by_user = p24[p24["user_id"] != ""].groupby("user_id")["category"].apply(lambda s: (s == "fraud").any())
    users24_fraud_set = set(fraud24_by_user[fraud24_by_user].index)
    users24_other = set(fraud24_by_user[~fraud24_by_user].index)
    for label, group in [("fraud_accounts_2024", users24_fraud_set), ("baseline_non_fraud_accounts_2024", users24_other)]:
        persistence.append({"metric": f"{label}_seen_in_2020_any_election", "numerator": len(group & users20_any), "denominator": len(group)})
        persistence.append({"metric": f"{label}_posted_fraud_in_2020", "numerator": len(group & users20_fraud), "denominator": len(group)})
    acc24 = acc[acc["cycle"] == 2024]
    for label in ("attention_elite", "volume_elite"):
        group = set(acc24.loc[acc24[label], "user_id"])
        persistence.append({"metric": f"{label}_2024_posted_fraud_in_2020", "numerator": len(group & users20_fraud), "denominator": len(group)})
    persistence = pd.DataFrame(persistence)
    persistence["value"] = persistence["numerator"] / persistence["denominator"].replace(0, np.nan)
    persistence.to_csv(tables / "persistence.csv", index=False)
    print("aggregate: wrote tables to", tables)


# ---------------------------------------------------------------------------
# Stage 3: coding samples
# ---------------------------------------------------------------------------


def run_samples(out_root, per_stratum, top_n, seed):
    rows = []
    for cycle in (2020, 2024):
        posts, _, _ = load_posts(out_root, cycle)
        posts = posts[posts["in_election"] & posts["category"].isin(["fraud", "integrity"])]
        for reason, sub in posts.groupby("match_reason"):
            sample = sub.sample(n=min(per_stratum, len(sub)), random_state=seed)
            rows.append(sample.assign(sample_stratum=f"random|{reason}"))
        fraud = posts[posts["category"] == "fraud"]
        top = pd.concat([fraud.nlargest(top_n, "retweets"), fraud.nlargest(top_n, "likes")]).drop_duplicates("id")
        rows.append(top.assign(sample_stratum="top_engagement|strong_text_match"))
    sample = pd.concat(rows, ignore_index=True).drop_duplicates(["cycle", "id"])
    columns = ["cycle", "id", "date", "handle", "sample_stratum", "match_reason", "category", "family", "strong_terms", "broad_terms",
               "metadata_terms", "retweets", "likes", "url", "text"]
    sample = sample[columns].copy()
    for column in ("human_explicit_fraud", "human_integrity_discourse", "human_stance", "human_notes",
                   "llm_explicit_fraud", "llm_integrity_discourse", "llm_stance", "llm_notes"):
        sample[column] = ""
    sample.to_csv(out_root / "validation_sample.csv", index=False, encoding="utf-8")
    print(f"samples: {len(sample)} posts in validation_sample.csv")

    accounts = pd.read_parquet(LOCAL_DIR / "fraud_accounts.parquet")
    sheets = []
    for cycle, acc in accounts.groupby("cycle"):
        by_attention = acc.assign(_eng=acc["fraud_retweets"] + acc["fraud_likes"]).nlargest(50, "_eng").drop(columns="_eng")
        by_volume = acc.nlargest(50, "fraud_posts")
        sheet = pd.concat([by_attention.assign(coding_stratum="top50_attention"), by_volume.assign(coding_stratum="top50_volume")])
        sheet = sheet.groupby("user_id", as_index=False).agg({**{c: "first" for c in sheet.columns if c not in ("user_id", "coding_stratum")},
                                                              "coding_stratum": lambda s: "+".join(sorted(set(s)))})
        sheets.append(sheet)
    sheet = pd.concat(sheets, ignore_index=True)
    for column in ("human_account_type", "human_notes", "llm_account_type", "llm_notes"):
        sheet[column] = ""
    sheet.to_csv(out_root / "account_coding_sheet.csv", index=False, encoding="utf-8")
    print(f"samples: {len(sheet)} accounts in account_coding_sheet.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["extract", "aggregate", "samples"])
    parser.add_argument("--cycles", default="2020,2024")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output-dir", type=Path, default=CODES_DIR / "processed")
    parser.add_argument("--stage-dir", type=Path, default=None, help="Copy raw files here sequentially before parsing (for slow spinning disks).")
    parser.add_argument("--per-stratum", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()
    cycles = [int(c) for c in args.cycles.split(",") if c.strip()]
    if args.stage == "extract":
        run_extract(cycles, args.workers, args.output_dir, stage_dir=args.stage_dir)
    elif args.stage == "aggregate":
        run_aggregate(args.output_dir)
    else:
        run_samples(args.output_dir, args.per_stratum, args.top_n, args.seed)


if __name__ == "__main__":
    main()

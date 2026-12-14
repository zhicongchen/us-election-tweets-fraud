"""Intercoder reliability and coder-robustness of the coded findings.

Coders are collected automatically from the coding sheets and the local-model
outputs of llm_annotate.py:
    llm        provisional interactive LLM pass (llm_* columns of the coding sheets)
    human1/2   human coders: the blind sheets in processed/human_coding/ (human_coding.py)
    <model>    each local model in processed/llm_local/ (e.g. qwen3.8, gemma4)
Only coders with labels are used. Labels are normalized first (yes/no/1/0/true/
false; account types as codes or full names).

Every coder's post codes rest on one question, the author's position toward any
U.S. election-fraud claim in the post (codebook-2026-10-20 in llm_annotate.py):
explicit_fraud is "the post involves a fraud claim" (position is not no_claim),
and "side" is S (supports the claim) or R (rejects or mocks it), missing for
neutral, unclear, and no-claim posts. The interactive pass's stance codes are
mapped onto position.

Outputs (analysis/processed/):
    reliability.csv       Krippendorff's alpha (nominal) and percent agreement for
                          every coder pair and variable
    group_reliability.csv one multi-coder alpha per model group (DEFAULT_GROUPS),
                          with unanimous and majority shares; each group also adds a
                          majority-vote coder (majority_<group>) to the other outputs
    coder_findings.csv    the paper's position and author-type findings recomputed
                          under each coder

Run from the project root:
    python analysis/reliability.py
"""

import argparse
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

import pandas as pd

CODES_DIR = Path(__file__).resolve().parent
# No single letters here: "N" is the neutral stance code.
TRUE = {"1", "1.0", "true", "yes"}
FALSE = {"0", "0.0", "false", "no"}
ACCOUNT_CODES = {"political_elite": "P", "media_elite": "M", "institutional_actor": "I",
                 "movement_activist_elite": "V", "ordinary_user": "O", "unclear": "U"}
# The prompt also asks "integrity"; it is not analysed (trio alpha 0.35 under codebook-2026-10-20).
POST_VARIABLES = ["explicit_fraud", "position", "stance", "side"]
# Interactive pass: column in validation_sample.csv for each variable it coded.
INTERACTIVE_COLUMNS = {"explicit_fraud": "llm_explicit_fraud", "stance": "llm_stance", "author_type": "llm_author_type"}


def normalize(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    low = text.lower()
    if low in TRUE:
        return "1"
    if low in FALSE:
        return "0"
    if low in ACCOUNT_CODES:
        return ACCOUNT_CODES[low]
    return text.upper() if len(text) == 1 else low


def krippendorff_alpha_nominal(units):
    """units: list of lists of labels (one list per coded unit, None = missing)."""
    coincidences = Counter()
    for labels in units:
        values = [v for v in labels if v is not None]
        m = len(values)
        if m < 2:
            continue
        for a, b in permutations(range(m), 2):
            coincidences[(values[a], values[b])] += 1 / (m - 1)
    n = sum(coincidences.values())
    if n == 0:
        return float("nan"), 0
    marginals = Counter()
    for (a, _), weight in coincidences.items():
        marginals[a] += weight
    observed = sum(w for (a, b), w in coincidences.items() if a != b) / n
    expected = sum(marginals[a] * marginals[b] for a in marginals for b in marginals if a != b) / (n * (n - 1))
    return (1 - observed / expected if expected else 1.0), int(round(n / 2))


def local_model_files(processed, kind):
    """{coder name: path} for llm_annotate.py outputs, e.g. posts_qwen3.8_latest.csv -> 'qwen3.8'."""
    files = {}
    for path in sorted((processed / "llm_local").glob(f"{kind}_*.csv")):
        name = path.stem[len(kind) + 1:].replace("_latest", "")
        files[name] = path
    return files


# Interactive pass: its stance codes (endorse, counter-accusation, rebut, neutral, ambiguous, non-U.S., none) as positions.
STANCE_TO_POSITION = {"E": "supports", "C": "supports", "R": "rejects_or_mocks", "N": "neutral_report",
                      "A": "unclear", "X": "no_claim", "-": "no_claim"}


def side(position):
    """S or R for posts whose author takes a side on the fraud claim, else missing."""
    return {"supports": "S", "rejects_or_mocks": "R"}.get(position)


def with_side(frame):
    """Derive explicit_fraud and side from position, so a coder's codes cannot contradict each other."""
    if "position" in frame:
        frame["position"] = frame["position"].replace({"U": "unclear"})  # normalize() maps "unclear" to the account code
        frame["explicit_fraud"] = frame["position"].map(lambda p: None if pd.isna(p) else ("0" if p == "no_claim" else "1"))
        frame["side"] = frame["position"].map(side)
        # Stance as the paper reports its reliability: supports, rejects or mocks, or neither (O).
        frame["stance"] = frame["position"].map(lambda p: None if pd.isna(p) else (side(p) or "O"))
    return frame


def human_files(processed, kind):
    """{'human1': path, 'human2': path} for the blind sheets written by human_coding.py."""
    return {f"human{p.stem[-1]}": p for p in sorted((processed / "human_coding").glob(f"{kind}_coder*.csv"))}


def post_coders(processed):
    sheet = pd.read_csv(processed / "validation_sample.csv", dtype={"id": str})
    interactive = pd.DataFrame({var: sheet[col].map(normalize) for var, col in INTERACTIVE_COLUMNS.items() if col in sheet.columns})
    interactive["position"] = interactive.pop("stance").map(STANCE_TO_POSITION)
    coders = {"llm": with_side(interactive)}
    for name, path in human_files(processed, "posts").items():
        coded = pd.read_csv(path, dtype={"id": str})
        merged = sheet[["cycle", "id"]].merge(coded, on=["cycle", "id"], how="left")
        frame = pd.DataFrame({"position": merged["position"].map(normalize)})
        if frame.notna().any().any():
            coders[name] = with_side(frame)
    for name, path in local_model_files(processed, "posts").items():
        out = pd.read_csv(path, dtype={"id": str})
        merged = sheet[["cycle", "id"]].merge(out, on=["cycle", "id"], how="left")
        coders[name] = with_side(pd.DataFrame({var: merged[var].map(normalize)
                                               for var in ("position", "author_type")
                                               if var in merged.columns}))
    return sheet, coders


def account_coders(processed):
    sheet = pd.read_csv(processed / "account_coding_sheet.csv", dtype={"user_id": str})
    coders = {"llm": pd.DataFrame({"account_type": sheet["llm_account_type"].map(normalize)})}
    for name, path in human_files(processed, "accounts").items():
        coded = pd.read_csv(path, dtype={"user_id": str})
        merged = sheet[["cycle", "user_id"]].merge(coded, on=["cycle", "user_id"], how="left")
        labels = merged["account_type"].map(normalize)
        if labels.notna().any():
            coders[name] = pd.DataFrame({"account_type": labels})
    for name, path in local_model_files(processed, "accounts").items():
        out = pd.read_csv(path, dtype={"user_id": str})
        merged = sheet[["cycle", "user_id"]].merge(out, on=["cycle", "user_id"], how="left")
        coders[name] = pd.DataFrame({"account_type": merged["author_type"].map(normalize)})
    return sheet, coders


STRATA = {"random|strong_text_match": "explicit phrase", "random|broad_text_plus_anchor": "broad phrase",
          "random|url_or_metadata_match": "hashtag/URL", "top_engagement|strong_text_match": "most-engaged"}


def pairwise(sheet_name, coders, variables, strata=None):
    """Alpha for every coder pair: pooled ('all') and, for posts, within each sample stratum.

    Within a stratum where nearly every item has the same label (e.g. explicit_fraud among
    explicit-phrase posts), alpha is uninformative; read percent agreement there.
    """
    rows = []
    groups = [("all", None)] + ([(label, strata == code) for code, label in STRATA.items()] if strata is not None else [])
    for var in variables:
        for group, mask in groups:
            for a, b in combinations(coders, 2):
                if var not in coders[a] or var not in coders[b]:
                    continue
                xs, ys = coders[a][var], coders[b][var]
                if mask is not None:
                    xs, ys = xs[mask.to_numpy()], ys[mask.to_numpy()]
                units = [[x, y] for x, y in zip(xs, ys) if pd.notna(x) and pd.notna(y)]
                if not units:
                    continue
                alpha, n = krippendorff_alpha_nominal(units)
                rows.append({"sheet": sheet_name, "variable": var, "stratum": group, "coder_a": a, "coder_b": b, "units": n,
                             "percent_agreement": sum(x == y for x, y in units) / len(units), "krippendorff_alpha": alpha})
    return rows


def findings(sheet, coders, accounts, account_coders_, processed):
    """Every coded number in the paper (sections 4.3-4.4, Table 4), recomputed under each coder."""
    top = pd.read_csv(processed / "top_fraud_posts.csv", dtype={"id": str})[["cycle", "id", "share_of_fraud_retweets"]]
    shares = sheet[["cycle", "id"]].merge(top, on=["cycle", "id"], how="left")["share_of_fraud_retweets"]
    stratum = sheet["sample_stratum"]
    is_top = stratum.str.startswith("top")
    rows = []

    def add(coder, cycle, finding, value, n):
        rows.append({"coder": coder, "cycle": cycle, "finding": finding, "value": value, "n": int(n)})

    for coder, labels in coders.items():
        for cycle in (2020, 2024):
            in_cycle = sheet["cycle"] == cycle
            if "explicit_fraud" in labels:
                for code, name in (("random|strong_text_match", "explicit-phrase"), ("random|url_or_metadata_match", "hashtag/URL"),
                                   ("random|broad_text_plus_anchor", "broad-phrase")):
                    vals = labels.loc[in_cycle & (stratum == code), "explicit_fraud"].dropna()
                    add(coder, cycle, f"random {name} posts: share that are fraud claims",
                        (vals == "1").mean() if len(vals) else float("nan"), len(vals))
            if "position" in labels:
                # Shares of all coded posts (or of all their retweets), then supports among posts that take a side.
                random = labels.loc[in_cycle & (stratum == "random|strong_text_match"), "position"].dropna()
                sided = random[random.isin(["supports", "rejects_or_mocks"])]
                for code in ("supports", "rejects_or_mocks", "neutral_report"):
                    add(coder, cycle, f"random explicit-phrase posts: share {code}",
                        (random == code).mean() if len(random) else float("nan"), len(random))
                add(coder, cycle, "random explicit-phrase posts taking a side: share supports",
                    (sided == "supports").mean() if len(sided) else float("nan"), len(sided))
                top_mask = in_cycle & is_top & labels["position"].notna()
                total = shares[top_mask].sum()
                for code in ("supports", "rejects_or_mocks", "neutral_report"):
                    value = shares[top_mask & (labels["position"] == code)].sum() / total if total else float("nan")
                    add(coder, cycle, f"most-engaged posts: share of their retweets, {code}", value, top_mask.sum())
                sided_mask = top_mask & labels["side"].notna()
                total = shares[sided_mask].sum()
                add(coder, cycle, "most-engaged posts taking a side: share of their retweets, supports",
                    shares[sided_mask & (labels["side"] == "S")].sum() / total if total else float("nan"), sided_mask.sum())
                # Sensitivity: the same shares without the single most-retweeted post of the cycle.
                rest = top_mask & (shares != shares[in_cycle & is_top].max())
                total = shares[rest].sum()
                for code in ("supports", "rejects_or_mocks"):
                    value = shares[rest & (labels["position"] == code)].sum() / total if total else float("nan")
                    add(coder, cycle, f"most-engaged posts excluding the top post: share of their retweets, {code}", value, rest.sum())
            if "author_type" in labels:
                top_mask = in_cycle & is_top & labels["author_type"].notna()
                total = shares[top_mask].sum()
                for code, name in (("P", "political"), ("M", "media"), ("V", "movement/influencer"), ("O", "ordinary")):
                    value = shares[top_mask & (labels["author_type"] == code)].sum() / total if total else float("nan")
                    add(coder, cycle, f"most-engaged posts: share of their retweets, author {name}", value, top_mask.sum())
    # Authors of the most-engaged posts typed from the account sheet (bio, followers) rather than from the
    # post text alone, for the posts whose author is one of the coded accounts.
    keys = accounts["cycle"].astype(str) + "|" + accounts["handle"].str.lower()
    post_keys = sheet["cycle"].astype(str) + "|" + sheet["handle"].str.lower()
    for coder, labels in account_coders_.items():
        lookup = labels["account_type"].groupby(keys).first()
        author = post_keys.map(lookup)
        for cycle in (2020, 2024):
            top_mask = (sheet["cycle"] == cycle) & is_top & shares.notna()
            covered = top_mask & author.notna()
            total = shares[covered].sum()
            add(coder, cycle, "most-engaged posts by coded accounts: share of all their retweets covered",
                total / shares[top_mask].sum() if shares[top_mask].sum() else float("nan"), covered.sum())
            for code, name in (("P", "political"), ("M", "media"), ("V", "movement/influencer"), ("O", "ordinary"), ("I", "institutional")):
                value = shares[covered & (author == code)].sum() / total if total else float("nan")
                add(coder, cycle, f"most-engaged posts by coded accounts: share of their retweets, account {name}", value, covered.sum())
    top50 = accounts["coding_stratum"].str.contains("attention")
    for coder, labels in account_coders_.items():
        for cycle in (2020, 2024):
            mask = (accounts["cycle"] == cycle) & top50 & labels["account_type"].notna()
            counts = labels.loc[mask, "account_type"].value_counts()
            for code, name in (("P", "political"), ("M", "media"), ("V", "movement/influencer"), ("O", "ordinary"), ("I", "institutional")):
                add(coder, cycle, f"top-50 attention accounts: number {name}", int(counts.get(code, 0)), mask.sum())
    return pd.DataFrame(rows)


DEFAULT_GROUPS = {"trio": ["qwen3.5_9b", "qwen3.8", "glm-4.7-flash"]}


def add_majority(coders, members, name):
    """Majority-vote coder: the label chosen by more than half of the members, else missing."""
    present = [m for m in members if m in coders]
    if len(present) < 3:
        return False
    variables = set.intersection(*(set(coders[m].columns) for m in present))
    votes = {}
    for var in variables:
        frame = pd.concat([coders[m][var].rename(m) for m in present], axis=1)

        def vote(row):
            values = [v for v in row if pd.notna(v)]
            if not values:
                return None
            label, n = Counter(values).most_common(1)[0]
            return label if n > len(present) / 2 else None

        votes[var] = frame.apply(vote, axis=1)
    coders[name] = pd.DataFrame(votes)
    return True


def group_alpha(sheet_name, coders, members, variables, group, strata=None):
    """One multi-coder alpha across all members (units with at least two labels)."""
    present = [m for m in members if m in coders]
    rows = []
    if len(present) < 2:
        return rows
    for var in variables:
        if any(var not in coders[m] for m in present):
            continue
        mask = pd.Series(True, index=coders[present[0]].index)
        columns = [coders[m][var][mask] for m in present]
        units = [[v if pd.notna(v) else None for v in values] for values in zip(*columns)]
        alpha, _ = krippendorff_alpha_nominal(units)
        n = sum(sum(v is not None for v in u) >= 2 for u in units)
        complete = [u for u in units if None not in u]
        unanimous = sum(len(set(u)) == 1 for u in complete) / len(complete) if complete else float("nan")
        majority = sum(Counter(u).most_common(1)[0][1] > len(u) / 2 for u in complete) / len(complete) if complete else float("nan")
        rows.append({"sheet": sheet_name, "group": group, "coders": "+".join(present), "variable": var, "units": n,
                     "unanimous_share": unanimous, "majority_share": majority, "krippendorff_alpha": alpha})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=CODES_DIR / "processed")
    args = parser.parse_args()
    sheet, coders = post_coders(args.processed_dir)
    accounts, acc_coders = account_coders(args.processed_dir)
    group_rows = []
    for group, members in DEFAULT_GROUPS.items():
        group_rows += group_alpha("posts", coders, members, POST_VARIABLES, group, strata=sheet["sample_stratum"])
        group_rows += group_alpha("accounts", acc_coders, members, ["account_type"], group)
        add_majority(coders, members, f"majority_{group}")
        add_majority(acc_coders, members, f"majority_{group}")
    pd.DataFrame(group_rows).to_csv(args.processed_dir / "group_reliability.csv", index=False)
    rel = pd.DataFrame(pairwise("posts", coders, POST_VARIABLES, strata=sheet["sample_stratum"]) + pairwise("accounts", acc_coders, ["account_type"]),
                       columns=["sheet", "variable", "stratum", "coder_a", "coder_b", "units", "percent_agreement", "krippendorff_alpha"])
    rel.to_csv(args.processed_dir / "reliability.csv", index=False)
    found = findings(sheet, coders, accounts, acc_coders, args.processed_dir)
    found.to_csv(args.processed_dir / "coder_findings.csv", index=False)
    print("post coders:", ", ".join(coders), "| account coders:", ", ".join(acc_coders))
    print(rel[rel["stratum"] == "all"].round(3).to_string(index=False) if len(rel) else "No coder pair with labels yet.")
    if group_rows:
        print(pd.DataFrame(group_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

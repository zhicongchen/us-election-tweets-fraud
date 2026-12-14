"""Merge coding labels into the v2 coding sheets and summarize them.

Labels come from the plain-text files in analysis/processed/llm_coding/ (a provisional
first pass by an LLM, Claude Opus 5.5). Human coders fill the human_* columns of
the same sheets; agreement between human and LLM labels (and between two human
coders) is then computed from those columns.

Stance codes: E = alleges fraud by Democrats / against Trump's side (the dominant
delegitimation claim), C = alleges fraud by Republicans / Trump's side (including
counter-accusations), R = rebuts or mocks fraud claims, N = neutral report,
A = ambiguous, X = not about U.S. election fraud, - = not fraud-related.
Account codes: P political elite, M media elite, I institutional actor,
V movement/activist elite (incl. high-profile influencers and celebrities),
O ordinary user, U unclear.

Run from the project root:
    python analysis/coding_summary.py
"""

import argparse
from pathlib import Path

import pandas as pd

CODES_DIR = Path(__file__).resolve().parent
STANCE_LABELS = {"E": "endorse", "C": "counter_accusation", "R": "rebut_or_mock", "N": "neutral_report",
                 "A": "ambiguous", "X": "not_us_election_fraud", "-": "not_fraud_related"}
ACCOUNT_LABELS = {"P": "political_elite", "M": "media_elite", "I": "institutional_actor",
                  "V": "movement_activist_elite", "O": "ordinary_user", "U": "unclear"}


def read_codes(path, names):
    return pd.read_csv(path, sep=" ", header=None, names=names, dtype=str)


def merge_llm_codes(processed: Path):
    coding = processed / "llm_coding"
    sample = pd.read_csv(processed / "validation_sample.csv", dtype={"id": str})
    sample["row"] = range(len(sample))
    strong = read_codes(coding / "random_strong.txt", ["row", "explicit", "integrity", "stance"])
    broad = pd.concat([
        read_codes(coding / "random_broad.txt", ["row", "integrity", "explicit", "stance"]),
        read_codes(coding / "random_meta.txt", ["row", "integrity", "explicit", "stance"]),
    ])
    top = pd.concat([read_codes(coding / f"top_{c}.txt", ["row", "stance", "author_type"]) for c in (2020, 2024)])
    top["explicit"], top["integrity"] = "1", "0"
    labels = pd.concat([strong, broad, top], ignore_index=True)
    labels["row"] = labels["row"].astype(int)
    assert labels["row"].is_unique and set(labels["row"]) == set(sample["row"]), "labels must cover every sample row once"
    sample = sample.drop(columns=[c for c in sample.columns if c.startswith("llm_")]).merge(labels, on="row", how="left")
    sample = sample.rename(columns={"explicit": "llm_explicit_fraud", "integrity": "llm_integrity_discourse",
                                    "stance": "llm_stance", "author_type": "llm_author_type"})
    sample["llm_stance_label"] = sample["llm_stance"].map(STANCE_LABELS)
    sample["llm_author_type_label"] = sample["llm_author_type"].map(ACCOUNT_LABELS)
    sample["llm_notes"] = "provisional LLM coding (Claude Opus 5.5, 2026-09-23); verify by human coding"
    sample.drop(columns="row").to_csv(processed / "validation_sample.csv", index=False, encoding="utf-8")

    accounts = pd.read_csv(processed / "account_coding_sheet.csv", dtype={"user_id": str})
    codes = read_codes(coding / "accounts.txt", ["row", "llm_account_type"])
    assert len(codes) == len(accounts)
    accounts["llm_account_type"] = codes["llm_account_type"].map(ACCOUNT_LABELS).values
    accounts["llm_notes"] = "provisional LLM coding from handle, display name, bio, followers; verify"
    accounts.to_csv(processed / "account_coding_sheet.csv", index=False, encoding="utf-8")
    return sample, accounts


def summarize(sample, accounts, processed: Path):
    random = sample[sample["sample_stratum"].str.startswith("random")]
    rows = []
    for (cycle, stratum), group in random.groupby(["cycle", "sample_stratum"]):
        explicit = group["llm_explicit_fraud"].astype(int)
        integrity = group["llm_integrity_discourse"].astype(int)
        rows.append({
            "cycle": cycle,
            "stratum": stratum,
            "n": len(group),
            "share_fraud_claim_or_discussion": explicit.mean(),
            "share_election_integrity_related": integrity.mean() if stratum != "random|strong_text_match" else float("nan"),
            "share_endorse": (group["llm_stance"] == "E").mean(),
            "share_counter_accusation": (group["llm_stance"] == "C").mean(),
            "share_rebut_or_mock": (group["llm_stance"] == "R").mean(),
            "share_neutral": (group["llm_stance"] == "N").mean(),
            "share_ambiguous_or_other": group["llm_stance"].isin(["A", "X"]).mean(),
            "share_not_fraud_related": (group["llm_stance"] == "-").mean(),
        })
    pd.DataFrame(rows).to_csv(processed / "coding_validation_summary.csv", index=False)

    # Attention by stance and author type among the most-engaged fraud posts.
    top = sample[sample["sample_stratum"].str.startswith("top")].copy()
    top_posts = pd.read_csv(processed / "top_fraud_posts.csv", dtype={"id": str})[["cycle", "id", "share_of_fraud_retweets", "share_of_fraud_likes"]]
    top = top.merge(top_posts, on=["cycle", "id"], how="left")
    out = []
    for dimension in ("llm_stance_label", "llm_author_type_label"):
        for (cycle, value), group in top.groupby(["cycle", dimension]):
            out.append({
                "cycle": cycle, "dimension": dimension.replace("llm_", "").replace("_label", ""), "value": value,
                "posts": len(group),
                "share_of_all_fraud_retweets": group["share_of_fraud_retweets"].sum(),
                "share_of_all_fraud_likes": group["share_of_fraud_likes"].sum(),
            })
    attention = pd.DataFrame(out)
    coverage = top.groupby("cycle")[["share_of_fraud_retweets", "share_of_fraud_likes"]].sum()
    attention = attention.merge(coverage.rename(columns=lambda c: "coded_posts_" + c).reset_index(), on="cycle")
    attention["share_within_coded_retweets"] = attention["share_of_all_fraud_retweets"] / attention["coded_posts_share_of_fraud_retweets"]
    attention.to_csv(processed / "top_post_attention_by_stance_and_author.csv", index=False)

    acc = []
    for (cycle, stratum), group in accounts.groupby(["cycle", "coding_stratum"]):
        for label, count in group["llm_account_type"].value_counts().items():
            acc.append({"cycle": cycle, "coding_stratum": stratum, "account_type": label, "accounts": count, "share": count / len(group)})
    pd.DataFrame(acc).to_csv(processed / "account_types.csv", index=False)
    print("wrote coding_validation_summary.csv, top_post_attention_by_stance_and_author.csv, account_types.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=CODES_DIR / "processed")
    args = parser.parse_args()
    sample, accounts = merge_llm_codes(args.processed_dir)
    summarize(sample, accounts, args.processed_dir)


if __name__ == "__main__":
    main()

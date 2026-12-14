"""Benchmarks for the concentration results (added 2026-10-22 for the Political Communication revision).

Two questions a reviewer will ask of Tables 3 and the "volume from the many, attention from
the few" claim:

1. Is the account-level pattern specific to fraud talk? The same top-1% volume and attention
   elite definitions used for fraud-posting accounts (pipeline.py) are applied to all
   election-posting accounts in each cycle.
2. Is the 2020/2024 contrast in post-level concentration (271 vs 11 posts for half of fraud
   retweets) a corpus-size artifact? The 2020 fraud posts are subsampled to the size of the
   2024 fraud corpus (12,271 posts) and the post-level measures recomputed.

Reads local/posts/<cycle>/*.parquet (election posts only, deduplicated as in
pipeline.load_posts) and writes analysis/processed/benchmarks.csv.

Run from the project root:
    python analysis/benchmarks.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline import gini, posts_to_half

PROCESSED = Path(__file__).resolve().parent / "processed"
LOCAL = Path(__file__).resolve().parent.parent / "local"
COLUMNS = ["id", "user_id", "handle", "category", "retweets", "likes", "in_election"]
SUBSAMPLE_REPS = 200
SEED = 20261022


def load_election_posts(cycle):
    frames = []
    for path in sorted((LOCAL / "posts" / str(cycle)).glob("*.parquet")):
        if pq.ParquetFile(path).metadata.num_rows:
            frames.append(pd.read_parquet(path, columns=COLUMNS))
    posts = pd.concat(frames, ignore_index=True)
    posts["_engagement"] = posts["retweets"].fillna(0) + posts["likes"].fillna(0)
    posts = posts.sort_values(["id", "_engagement"]).drop_duplicates("id", keep="last").drop(columns="_engagement")
    posts = posts[posts["in_election"]].reset_index(drop=True)
    posts[["retweets", "likes"]] = posts[["retweets", "likes"]].fillna(0)
    return posts


def account_elites(posts):
    """Top-1% volume and attention elites, defined exactly as for fraud accounts in pipeline.py."""
    accounts = (
        posts[posts["user_id"] != ""]
        .groupby("user_id")
        .agg(posts=("id", "size"), retweets=("retweets", "sum"), likes=("likes", "sum"))
    )
    flags = {}
    for metric in ("posts", "retweets", "likes"):
        cutoff = accounts[metric].quantile(0.99)
        flags[metric] = (accounts[metric] >= cutoff) & (accounts[metric] > 0)
    accounts["volume_elite"] = flags["posts"]
    accounts["attention_elite"] = flags["retweets"] | flags["likes"]
    totals = accounts[["posts", "retweets"]].sum()
    rows = []
    for label in ("volume_elite", "attention_elite"):
        elite = accounts[accounts[label]]
        rows.append(
            {
                "elite_definition": label,
                "accounts": len(accounts),
                "elite_accounts": len(elite),
                "elite_share_of_posts": elite["posts"].sum() / totals["posts"],
                "elite_share_of_retweets": elite["retweets"].sum() / totals["retweets"],
                "overlap_with_other_elite_set": int((elite["volume_elite"] & elite["attention_elite"]).sum()),
            }
        )
    return rows


def post_concentration(retweets):
    ordered = np.sort(np.asarray(retweets, dtype=float))[::-1]
    total = ordered.sum()
    return {
        "posts_to_50pct": posts_to_half(ordered),
        "top10_share": ordered[:10].sum() / total,
        "top100_share": ordered[:100].sum() / total,
        "top1pct_share": ordered[: max(1, math.ceil(len(ordered) * 0.01))].sum() / total,
        "gini": gini(ordered),
    }


def main():
    rows = []
    posts = {cycle: load_election_posts(cycle) for cycle in (2020, 2024)}
    for cycle, frame in posts.items():
        for subset, sub in (("all_election_posts", frame), ("fraud_posts", frame[frame["category"] == "fraud"])):
            for row in account_elites(sub):
                rows.append({"cycle": cycle, "analysis": "account_elites", "subset": subset, **row})
        rows.append({"cycle": cycle, "analysis": "handle_present", "subset": "elonmusk",
                     "value": int((frame["handle"].str.lower() == "elonmusk").sum())})

    # 2020 fraud posts subsampled to the size of the 2024 fraud corpus.
    fraud20 = posts[2020].loc[posts[2020]["category"] == "fraud", "retweets"].to_numpy()
    fraud24 = posts[2024].loc[posts[2024]["category"] == "fraud", "retweets"].to_numpy()
    rows.append({"cycle": 2024, "analysis": "post_concentration", "subset": "fraud_posts", "posts": len(fraud24),
                 **post_concentration(fraud24)})
    rows.append({"cycle": 2020, "analysis": "post_concentration", "subset": "fraud_posts", "posts": len(fraud20),
                 **post_concentration(fraud20)})
    rng = np.random.default_rng(SEED)
    draws = pd.DataFrame([post_concentration(rng.choice(fraud20, size=len(fraud24), replace=False))
                          for _ in range(SUBSAMPLE_REPS)])
    for stat in ("median", "2.5%", "97.5%"):
        values = draws.median() if stat == "median" else draws.quantile(float(stat[:-1]) / 100)
        rows.append({"cycle": 2020, "analysis": f"post_concentration_subsample_{stat}", "subset": "fraud_posts",
                     "posts": len(fraud24), **values.to_dict()})

    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "benchmarks.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()

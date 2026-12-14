"""Assemble the replication deposit (data availability statement; journal data review).

Platform terms allow sharing post and user IDs but not post text, so the deposit
contains IDs, classifications, coding labels, aggregate tables, code, and the
codebook, and no text, handles, display names, or bios. Upload ../deposit/ to a
DOI-minting repository (e.g. OSF or Harvard Dataverse) and put the DOI in the
manuscript's data availability statement.

Run from the project root (after pipeline.py aggregate, reliability.py, and supplement.py):
    python analysis/build_deposit.py
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

CODES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODES_DIR))
import pipeline  # noqa: E402

ROOT = CODES_DIR.parent
PROCESSED = CODES_DIR / "processed"
OUT = ROOT / "deposit"
POST_ID_COLUMNS = ["cycle", "id", "date", "category", "match_reason", "family", "specific_allegation", "counter_terms",
                   "is_reply", "is_quote"]
# Aggregate tables safe to share as they are (no text or account details).
TABLES = ["coverage.csv", "daily_coverage.csv", "prevalence.csv", "salience.csv", "bootstrap_ci.csv", "engagement_concentration.csv",
          "claim_families.csv", "account_concentration.csv", "persistence.csv", "term_totals.csv", "weekly.csv",
          "coding_validation_summary.csv", "top_post_attention_by_stance_and_author.csv", "account_types.csv",
          "reliability.csv", "group_reliability.csv", "coder_findings.csv", "benchmarks.csv"]

README = """# Replication deposit

**Paper:** Volume From the Many, Attention From the Few: Election-Fraud Discourse on Twitter/X Across the 2020 and 2024 U.S. Presidential Elections

## Contents

| Folder | What it holds |
|---|---|
| `post_ids/` | Every analyzed original election post (one row per tweet ID): cycle, date, classification (`category`: fraud, integrity, election), claim family, and flags. 2020 and 2024 in separate gzipped CSVs. |
| `coding/` | The coding samples with every coder's labels, keyed by tweet ID or user ID: the interactive LLM pass, each local model (Ollama), and human coders (when completed). No post text or account details. |
| `tables/` | All aggregate tables used in the paper and the online supplement. |
| `code/` | The full pipeline (`pipeline.py`, `processing.py`, ...) and its README. |
| `CODEBOOK.md` | The codebook exactly as given to the models (prompt version in the file). |

Each post's codes rest on one question, the author's `position` toward any U.S. election-fraud claim in it (supports / rejects or mocks / neutral report / unclear / no claim); `explicit_fraud` is true unless the position is no claim. The models' `integrity` answers are included but not analysed in the paper (see `CODEBOOK.md` and the online supplement, Appendix C).

## Source data

- 2020: Chen, E., Deb, A., & Ferrara, E. (2022). #Election2020: The first public Twitter dataset on the 2020 US presidential election. *Journal of Computational Social Science*, 5(1), 1–18. Distributed as tweet IDs and hydrated by the author.
- 2024: Balasubramanian, A., et al. (2024). A public dataset tracking social media discourse about the 2024 U.S. presidential election on Twitter/X (arXiv:2411.00376).

Post text, handles, and account details cannot be redistributed under the platforms' terms; they can be recovered from the source archives (2024) or by rehydrating the IDs (2020), subject to the platform's current API terms. Posts deleted or from suspended accounts cannot be recovered.

## Reproducing the results

See `code/README.md`. With the raw archives in place: `pipeline.py extract`, `pipeline.py aggregate`, `pipeline.py samples`, `benchmarks.py`, `reliability.py`, `figures.py`, `supplement.py`. The local-model coding (`llm_annotate.py`) records each model's digest and the Ollama version in its output for exact replication.

## License

- Data (`post_ids/`, `coding/`, `tables/`) and `CODEBOOK.md`: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Tweet and user IDs remain subject to X's terms for their use.
- Code (`code/`): MIT License, see `code/LICENSE`.
"""

MIT_LICENSE = """MIT License

Copyright (c) 2026 Zhicong Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("post_ids", "coding", "tables", "code"):
        (OUT / sub).mkdir(parents=True)

    for cycle in (2020, 2024):
        posts, _, _ = pipeline.load_posts(PROCESSED, cycle)
        posts = posts[posts["in_election"]]
        posts[POST_ID_COLUMNS].sort_values(["date", "id"]).to_csv(OUT / "post_ids" / f"analyzed_posts_{cycle}.csv.gz", index=False)
        print(f"{cycle}: {len(posts):,} post IDs")

    sample = pd.read_csv(PROCESSED / "validation_sample.csv", dtype={"id": str})
    labels = sample[["cycle", "id", "sample_stratum", "match_reason", "category"] + [c for c in sample.columns if c.startswith("llm_") and c != "llm_notes"]]
    for path in sorted((PROCESSED / "llm_local").glob("posts_*.csv")):
        name = path.stem[len("posts_"):]
        coded = pd.read_csv(path, dtype={"id": str})
        keep = [c for c in ("explicit_fraud", "integrity", "position", "accused", "stance", "author_type", "consistent") if c in coded.columns]
        labels = labels.merge(coded[["cycle", "id"] + keep].rename(columns={c: f"{name}__{c}" for c in keep}), on=["cycle", "id"], how="left")
    for path in sorted((PROCESSED / "human_coding").glob("posts_coder*.csv")):
        coded = pd.read_csv(path, dtype={"id": str})
        keep = ["position"]
        if coded[keep].notna().any().any():
            labels = labels.merge(coded[["cycle", "id"] + keep].rename(columns={c: f"{path.stem}__{c}" for c in keep}), on=["cycle", "id"], how="left")
    labels.to_csv(OUT / "coding" / "posts_coded.csv", index=False)

    accounts = pd.read_csv(PROCESSED / "account_coding_sheet.csv", dtype={"user_id": str})
    acc = accounts[["cycle", "user_id", "coding_stratum", "fraud_posts", "fraud_retweets", "fraud_likes", "llm_account_type"]]
    for path in sorted((PROCESSED / "llm_local").glob("accounts_*.csv")):
        coded = pd.read_csv(path, dtype={"user_id": str})
        acc = acc.merge(coded[["cycle", "user_id", "author_type"]].rename(columns={"author_type": f"{path.stem[len('accounts_'):]}__account_type"}),
                        on=["cycle", "user_id"], how="left")
    for path in sorted((PROCESSED / "human_coding").glob("accounts_coder*.csv")):
        coded = pd.read_csv(path, dtype={"user_id": str})
        if coded["account_type"].notna().any():
            acc = acc.merge(coded[["cycle", "user_id", "account_type"]].rename(columns={"account_type": f"{path.stem}__account_type"}),
                            on=["cycle", "user_id"], how="left")
    acc.to_csv(OUT / "coding" / "accounts_coded.csv", index=False)

    for name in TABLES:
        if (PROCESSED / name).exists():
            shutil.copyfile(PROCESSED / name, OUT / "tables" / name)
    top = pd.read_csv(PROCESSED / "top_fraud_posts.csv", dtype={"id": str})
    top[["cycle", "id", "date", "family", "strong_terms", "retweets", "likes", "share_of_fraud_retweets", "share_of_fraud_likes"]].to_csv(
        OUT / "tables" / "top_fraud_posts_ids.csv", index=False)

    for path in CODES_DIR.glob("*.py"):
        shutil.copyfile(path, OUT / "code" / path.name)
    shutil.copyfile(CODES_DIR / "README.md", OUT / "code" / "README.md")
    from llm_annotate import CODEBOOK, PROMPT_VERSION
    (OUT / "CODEBOOK.md").write_text(f"# Codebook\n\nPrompt version `{PROMPT_VERSION}`, used verbatim as the models' system prompt.\n\n"
                                     f"```text\n{CODEBOOK}\n```\n", encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "code" / "LICENSE").write_text(MIT_LICENSE, encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {OUT} ({size:,.0f} MB)")


if __name__ == "__main__":
    main()

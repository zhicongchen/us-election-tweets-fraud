"""Create blind coding sheets and the codebook for human coders.

Human coders must not see the LLM labels, the machine categories, or the sample
stratum, so this script writes separate sheets with only what a coder needs:
post text (or account details), shuffled with a fixed seed. Coder 1 codes every
item; coder 2 codes a random 20% subsample of posts and accounts for
intercoder reliability. reliability.py reads the filled sheets automatically.

Existing sheets are never overwritten (so coding in progress is safe); delete a
sheet yourself if you want it regenerated.

Run from the project root:
    python analysis/human_coding.py
Writes analysis/processed/human_coding/{posts,accounts}_coder{1,2}.csv and CODEBOOK.md.
"""

import sys
from pathlib import Path

import pandas as pd

CODES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODES_DIR))
from llm_annotate import CODEBOOK, POSITIONS, PROMPT_VERSION  # noqa: E402

SEED = 20261002
SECOND_CODER_SHARE = 0.20
POST_FIELDS = ["position", "notes"]
ACCOUNT_FIELDS = ["account_type", "notes"]

# Human coders skip the integrity question, which the paper does not analyse.
_start = CODEBOOK.index("integrity (true/false):")
HUMAN_CODEBOOK = CODEBOOK[:_start] + CODEBOOK[CODEBOOK.index("Examples:", _start):]
HUMAN_CODEBOOK = HUMAN_CODEBOOK.replace(" (integrity true)", "").replace("; code such posts under integrity instead", "")

INSTRUCTIONS = f"""# Human Coding Instructions

Codebook version: `{PROMPT_VERSION}` (the automated coders' prompt without the integrity question, which the paper does not analyse, so human and model labels are comparable).

## Files

- `posts_coder1.csv`: all 833 posts, for coder 1. `posts_coder2.csv`: a random 20% for coder 2.
- `accounts_coder1.csv`: all 198 accounts, for coder 1. `accounts_coder2.csv`: a random 20% for coder 2.

Rows are shuffled. Do not look at the automated labels or at each other's sheets until both coders are finished. Code independently, then discuss disagreements only after reliability has been computed (`python analysis/reliability.py`).

## How to fill the post sheets

Fill only these columns; leave the others unchanged.

| Column | Allowed values |
|---|---|
| `position` | {", ".join(f"`{p}`" for p in POSITIONS)} |
| `notes` | optional free text (for example, "sarcastic", "image needed") |

Use `position = no_claim` when the post involves no U.S. election-fraud claim. Open the `url` if the text alone is not enough, and note it in `notes`.

## How to fill the account sheets

| Column | Allowed values |
|---|---|
| `account_type` | `P`, `M`, `I`, `V`, `O`, `U` (definitions below) |
| `notes` | optional |

You may look up the account on X or the web; record what you used in `notes`.

## Definitions

```text
{HUMAN_CODEBOOK}
```

(The last line of the codebook is an instruction to the automated coders and does not apply to human coders.)
"""


def write_if_new(frame, path):
    if path.exists():
        print(f"kept existing {path.name} (delete it to regenerate)")
        return
    frame.to_csv(path, index=False, encoding="utf-8")
    print(f"wrote {path.name} ({len(frame)} rows)")


def main():
    processed = CODES_DIR / "processed"
    out = processed / "human_coding"
    out.mkdir(parents=True, exist_ok=True)

    posts = pd.read_csv(processed / "validation_sample.csv", dtype={"id": str})
    # Link to the post itself (the 2020 url field holds the first link inside the post, not the post).
    posts["url"] = "https://twitter.com/" + posts["handle"].fillna("i") + "/status/" + posts["id"]
    posts = posts[["cycle", "id", "date", "handle", "url", "text"]].sample(frac=1, random_state=SEED).reset_index(drop=True)
    for field in POST_FIELDS:
        posts[field] = ""
    write_if_new(posts, out / "posts_coder1.csv")
    write_if_new(posts.sample(frac=SECOND_CODER_SHARE, random_state=SEED + 1).reset_index(drop=True), out / "posts_coder2.csv")

    accounts = pd.read_csv(processed / "account_coding_sheet.csv", dtype={"user_id": str})
    accounts = accounts[["cycle", "user_id", "handle", "display_name", "description", "followers", "verified", "representative_url"]
                        if "representative_url" in accounts.columns else
                        ["cycle", "user_id", "handle", "display_name", "description", "followers", "verified"]]
    accounts = accounts.sample(frac=1, random_state=SEED).reset_index(drop=True)
    for field in ACCOUNT_FIELDS:
        accounts[field] = ""
    write_if_new(accounts, out / "accounts_coder1.csv")
    write_if_new(accounts.sample(frac=SECOND_CODER_SHARE, random_state=SEED + 1).reset_index(drop=True), out / "accounts_coder2.csv")

    (out / "CODEBOOK.md").write_text(INSTRUCTIONS, encoding="utf-8")
    print("wrote CODEBOOK.md")


if __name__ == "__main__":
    main()

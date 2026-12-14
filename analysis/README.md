# Cross-Cycle US Election-Fraud Tweets

## Current pipeline (v2, 2026-09-23)

The manuscript (`../paper_draft.md`) uses **only** the v2 pipeline. All v2 outputs live inside `analysis/`: tables and intermediate files in `analysis/processed/`, figures in `analysis/figures/`. The v1 aggregate pipeline summed engagement over every record. In the 2020 archive most records are retweets that carry the retweeted original's cumulative counts, and the old 2024 input repeated embedded posts. v1 also counted "big lie" as a fraud claim and lost most 2024 user IDs when parsing. **The v1 analysis scripts and outputs were deleted on 2026-10-20 and should not be cited.**

| Script | Role |
|---|---|
| `pipeline.py extract` | Streams the raw archives file by file. Keeps *original* election posts (tweets, replies, and quotes; retweets are counted but dropped) inside the election-centred windows (2020-10-04 to 2021-01-02; 2024-10-06 to 2024-11-30). Writes one parquet file plus a stats JSON per raw file to `local/posts/<cycle>/` at the project root (git-ignored), and reuses them on rerun. |
| `pipeline.py aggregate` | Deduplicates by tweet ID (keeping the latest snapshot) and writes `processed/*.csv`: coverage, prevalence, salience with robustness variants, concentration, claim families, accounts, persistence, weekly and daily series, and top posts. |
| `pipeline.py samples` | Draws `processed/validation_sample.csv` (100 random posts per cycle × match type, plus the most-engaged fraud posts) and `processed/account_coding_sheet.csv` (top 50 accounts by attention and by volume per cycle). |
| `coding_summary.py` | Merges the coding labels in `processed/llm_coding/` into the two sheets and writes `coding_validation_summary.csv`, `top_post_attention_by_stance_and_author.csv`, and `account_types.csv`. The current labels are a provisional LLM pass; the human columns (`human_*`) are for human coders. |
| `benchmarks.py` | Benchmarks for the concentration results: the top-1% volume and attention elite definitions applied to all election-posting accounts, and 2020 fraud posts subsampled to the size of the 2024 fraud corpus (200 draws). Writes `processed/benchmarks.csv` (paper Table 3; supplement Tables D5–D6). |
| `figures.py` | Writes `figures/fig1_weekly_fraud_share.png`, `fig2_account_concentration.png`, and `fig3_claim_families.png` (numbered in order of first citation in the paper). |
| `reliability.py` | Collects every available coder (interactive LLM pass, each local model, the blind human sheets once filled, and a majority vote of the model group); stance is the position code alone (`side`: supports vs rejects or mocks), and the accused-party answers are not used. Writes Krippendorff's α and agreement for every coder pair (`processed/reliability.csv`), one multi-coder α for the model group (`processed/group_reliability.csv`), and every coded number in the paper under each coder (`processed/coder_findings.csv`; author shares of the most-engaged posts are typed from the account sheet). |
| `llm_annotate.py` | Reproducible LLM coding of both sheets with local models through Ollama (default `qwen3.8:latest`, `qwen3.5:9b`, `glm-4.7-flash:latest`, `gemma4:latest`; temperature 0, fixed seed, thinking off, JSON-schema output). Stance is asked as two questions (position toward the claim; who is accused); the paper uses position only. Records model digest, Ollama version, and prompt version per item. `--dry-run` prints the prompts; `--limit N` for a test; resumes if interrupted. Writes `processed/llm_local/` (earlier codebook versions are kept in subfolders). About an hour of GPU time for all four models. |
| `supplement.py` | Builds the online supplement `../paper_supplement.md` (Appendices A–E) from `processed/`. Rerun after any change above. |
| `human_coding.py` | Writes blind coding sheets for human coders (`processed/human_coding/`: post text or account details only, shuffled; coder 2 gets a 20% subsample) and `CODEBOOK.md`. Never overwrites existing sheets. |
| `build_submission.py` | Builds `../submission/`: anonymized manuscript (.docx, journal format, tables and figure captions after the references), title page, numbered figure files, and the word count, from `../paper_draft.md`. |
| `build_deposit.py` | Builds `../deposit/` for the data-availability statement: analyzed post IDs, all coders' labels keyed by ID, aggregate tables, code, and codebook. No post text or account details. |

Classification rules and record normalization live in `processing.py`, which the v2 pipeline imports. The v1 aggregate mode of `processing.py` is legacy and not used by the v2 pipeline.

Run from the project root:

```bash
python analysis/pipeline.py extract --cycles 2024 --workers 6
python analysis/pipeline.py extract --cycles 2020 --workers 8 --stage-dir analysis/processed/_stage
python analysis/pipeline.py aggregate
python analysis/pipeline.py samples --per-stratum 100 --top-n 100
python analysis/coding_summary.py
python analysis/benchmarks.py
python analysis/figures.py
python analysis/llm_annotate.py         # local LLM coders (Ollama)
python analysis/human_coding.py         # blind sheets for human coders (once)
python analysis/reliability.py
python analysis/supplement.py
python analysis/build_submission.py
python analysis/build_deposit.py
```

Notes:

- **2020 source (`D:/Twitter/US-Elections-2020`) is on an external spinning drive.** Use `--stage-dir` so that one thread copies files sequentially to local disk while workers parse the local copies. Many concurrent readers thrash the drive (about 7 MB/s versus about 70 MB/s sequential). Keep the worker count low. The 2020 extraction takes about 1.5 to 3 hours.
- The 2024 source defaults to `../../rawdata/us_election_tweets_2024/rawdata/x-24-us-election` (override with `ELECTION_RAW_ROOT_2024`). In X-24 the top-level `username` column is the handle; the nested `user` dict's `username` is the display name.
- 13 of the 2,232 hourly 2020 files are truncated at the source. They are read up to the truncation and flagged in the stats JSON.
- A worker crash leaves finished files in place, so rerun the same command to resume.

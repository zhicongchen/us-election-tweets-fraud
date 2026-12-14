# Replication deposit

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

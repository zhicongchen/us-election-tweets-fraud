"""Build the online supplement (Appendices A-E) from the pipeline outputs.

Regenerate after any rerun of pipeline.py, coding_summary.py, or reliability.py
so the supplement's tables always match the processed data.

Run from the project root:
    python analysis/supplement.py
Writes ../paper_supplement.md (project root).
"""

import sys
from pathlib import Path

import pandas as pd

CODES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODES_DIR))
import processing as P  # noqa: E402

PROCESSED = CODES_DIR / "processed"
OUT = CODES_DIR.parent / "paper_supplement.md"
FAMILY_LABELS = {
    "voter_fraud": "Voter fraud", "other_explicit_fraud": "Election fraud (generic)", "stolen_election": "Stolen election",
    "stop_the_steal": "Stop the Steal", "illegal_ballots": "Illegal ballots", "ballot_stuffing": "Ballot stuffing / fake ballots",
    "rigged_election": "Rigged election",
}


def table(frame, formats=None):
    """Plain markdown table (no tabulate dependency)."""
    formats = formats or {}
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                cells.append("")
            elif c in formats:
                cells.append(formats[c](v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


pct = lambda v: f"{v:.1%}"  # noqa: E731
ratio = lambda v: f"{v:.2f}"  # noqa: E731
count = lambda v: f"{int(v):,}"  # noqa: E731
code = lambda v: f"`{v}`"  # noqa: E731


def appendix_a():
    terms = pd.read_csv(PROCESSED / "term_totals.csv")
    wide = terms.pivot_table(index=["bucket", "term"], columns="cycle", values="posts", aggfunc="sum").reset_index()
    wide.columns = [str(c) for c in wide.columns]
    order = {"strong": 0, "broad": 1, "metadata": 2, "counter": 3}
    wide = wide.sort_values(["bucket", "2020"], key=lambda s: s.map(order) if s.name == "bucket" else -s.fillna(0))
    wide = wide.rename(columns={"bucket": "Bucket", "term": "Term", "2020": "2020 posts", "2024": "2024 posts"})
    strong = "; ".join(f"`{p.pattern}`" for p in P.STRONG_PATTERNS.values())
    broad = "; ".join(f"`{p.pattern}`" for p in P.BROAD_PATTERNS.values())
    meta = "; ".join(f"`{p.pattern}`" for p in P.METADATA_PATTERNS.values())
    counter = "; ".join(f"`{p.pattern}`" for p in P.COUNTER_NARRATIVE_PATTERNS.values())
    return f"""## Appendix A. Classification rules

All patterns are case-insensitive regular expressions applied to the post text, its hashtags, and its expanded URLs and media links (URL and metadata markers are matched against hashtags and links only). Retweets are excluded before classification (main text §3.2).

**Election anchor** (defines the denominator together with any match below): `{P.ELECTION_ANCHOR_REGEX.pattern}`

**Explicit fraud (strong phrases).** A post matching any of these is an explicit fraud post: {strong}

**Broader integrity (broad phrases).** Counted only when the post also matches the election anchor and no strong phrase: {broad}

**Broader integrity (hashtag and URL markers).** Counted only when no strong or broad phrase matches: {meta}

**Counter-narrative marker (tracked separately, never counted as fraud):** {counter}

**Specific-allegation subset** (robustness, Appendix D): {", ".join(f"*{t}*" for t in sorted(P.SPECIFIC_ALLEGATION_TERMS))}.

**Table A1. Posts matching each term, original election posts in the analysis windows**

A post can match several terms. Counter-marker counts include posts outside the election categories.

{table(wide, {"2020 posts": count, "2024 posts": count})}
"""


def appendix_b():
    fam = pd.read_csv(PROCESSED / "claim_families.csv")
    patterns = "\n".join(f"{i}. **{FAMILY_LABELS[f]}** (`{f}`): `{p.pattern}`" for i, (f, p) in enumerate(P.CLAIM_FAMILY_PATTERNS, 1))
    bench = pd.DataFrame([{"Claim family": FAMILY_LABELS.get(f, f), "Benchmark status": v["truth_status"],
                           "Assessment": v["source_note"], "Source": v["source_url"]} for f, v in P.TRUTH_BENCHMARK.items()])
    fam = fam.assign(claim_family=fam["claim_family"].map(FAMILY_LABELS))[
        ["cycle", "claim_family", "posts", "share_of_fraud_posts", "share_of_fraud_retweets", "share_of_fraud_likes",
         "share_of_fraud_retweets_excl_top10", "posts_to_50pct_of_family_retweets"]]
    fam.columns = ["Cycle", "Claim family", "Posts", "Share of fraud posts", "Share of fraud retweets", "Share of fraud likes",
                   "Share of fraud retweets, excl. top 10 posts", "Posts for 50% of family retweets"]
    return f"""## Appendix B. Claim families and fact-check benchmarks

Explicit fraud posts are assigned to the first family whose pattern matches, in this order; posts matching none (mostly the generic phrase *election fraud*) form the residual family *Election fraud (generic)*.

{patterns}

**Table B1. Published assessments linked to each family.** The benchmark describes the best-known claims in each family; it does not adjudicate individual posts.

{table(bench)}

**Table B2. Claim families by cycle**

{table(fam, {"Posts": count, "Share of fraud posts": pct, "Share of fraud retweets": pct, "Share of fraud likes": pct, "Share of fraud retweets, excl. top 10 posts": pct})}
"""


def appendix_c():
    summary = pd.read_csv(PROCESSED / "coding_validation_summary.csv")
    summary["stratum"] = summary["stratum"].str.replace("random|", "", regex=False).map(
        {"strong_text_match": "Explicit phrase", "broad_text_plus_anchor": "Broad phrase + anchor", "url_or_metadata_match": "Hashtag or URL marker"})
    # Stance is position only: claims of fraud by either side count as supporting a fraud claim.
    summary["share_supports"] = summary["share_endorse"] + summary["share_counter_accusation"]
    summary = summary[["cycle", "stratum", "n", "share_fraud_claim_or_discussion", "share_supports",
                       "share_rebut_or_mock", "share_neutral", "share_not_fraud_related"]]
    summary.columns = ["Cycle", "Match type", "n", "Fraud claim", "Supports", "Rebut/mock", "Neutral", "Not fraud-related"]
    reliability_path = PROCESSED / "reliability.csv"
    if reliability_path.exists() and len(pd.read_csv(reliability_path)):
        rel = pd.read_csv(reliability_path)
        rel.columns = ["Sheet", "Variable", "Stratum", "Coder A", "Coder B", "Units", "Agreement", "Krippendorff's α"]
        rel_text = table(rel, {"Units": count, "Agreement": pct, "Krippendorff's α": ratio})
    else:
        rel_text = "*[Run `python analysis/reliability.py` after coding.]*"
    group_path = PROCESSED / "group_reliability.csv"
    if group_path.exists() and group_path.stat().st_size > 1 and len(pd.read_csv(group_path)):
        grp = pd.read_csv(group_path)[["sheet", "coders", "variable", "units", "unanimous_share", "majority_share", "krippendorff_alpha"]]
        grp.columns = ["Sheet", "Coders", "Variable", "Units", "All agree", "Majority exists", "Krippendorff's α"]
        group_text = table(grp, {"Units": count, "All agree": pct, "Majority exists": pct, "Krippendorff's α": ratio})
    else:
        group_text = "*[Run `python analysis/reliability.py` after the model group has coded.]*"
    findings_path = PROCESSED / "coder_findings.csv"
    if findings_path.exists():
        found = pd.read_csv(findings_path)
        found["value"] = [f"{v:.0%}" if "share" in f else (f"{int(v)}" if pd.notna(v) else "") for v, f in zip(found["value"], found["finding"])]
        wide = found.pivot_table(index=["finding", "cycle"], columns="coder", values="value", aggfunc="first").reset_index()
        wide.columns = [str(c) for c in wide.columns]
        wide = wide.rename(columns={"finding": "Finding", "cycle": "Cycle"})
        findings_text = table(wide)
    else:
        findings_text = "*[Run `python analysis/reliability.py`.]*"
    from llm_annotate import CODEBOOK, DEFAULT_MODELS, OPTIONS, PROMPT_VERSION
    return f"""## Appendix C. Codebook, annotation procedure, and reliability

**Samples.** (1) A stratified random sample of 100 posts per cycle for each match type (600 posts); (2) the most-engaged explicit fraud posts, the top 100 by retweets and by likes in each cycle (233 posts), which account for 30% (2020) and 93% (2024) of all fraud retweets. (3) Accounts: the top 50 fraud-posting accounts by attention (retweets plus likes) and by volume in each cycle (198 accounts).

**Codebook.** The full codebook, used verbatim as the system prompt for automated annotation (prompt version `{PROMPT_VERSION}`):

```text
{CODEBOOK}
```

**Annotation procedure.** Four local open-weight models, served through Ollama, coded every item independently with the codebook above as the system prompt: {", ".join(f"`{m}`" for m in DEFAULT_MODELS)} (exact model digests and the Ollama version are recorded with every coded item). Decoding was greedy and fixed (`{OPTIONS}`), the models' thinking mode was off, and outputs were constrained to a JSON schema. The prompt asks one question about fraud claims: whether the post involves a claim of fraud in a U.S. election and, if so, the author's position toward it (*supports*, *rejects or mocks*, *neutral report*, *unclear*, or *no claim*), whoever is accused. A post counts as a fraud post (*explicit_fraud*) unless its position is *no claim*, so the two codes cannot contradict each other, and comparisons of support with rebuttal use the posts that take a side (*side*: supports versus rejects or mocks). The prompt also asks whether a post concerns election integrity; those answers are kept in the outputs but not analysed, because the models agreed poorly on them (α = 0.35). Two earlier versions were replaced and their outputs archived: the first asked for stance codes directly and was misread by two models; the second asked separately whether a post was a fraud claim, the author's position, and who was accused, and two models coded many rebuttals as not involving a fraud claim while agreement on the accused party was low (α = 0.41). The automated coding reported in the main text is the majority vote of `qwen3.8`, `qwen3.5`, and `glm-4.7-flash` (the label chosen by at least two of the three). The codes have not been validated against human coders.

**Table C1. Classification checks and stance by sample stratum (random samples, n = 100 each), interactive LLM pass.** *Supports* combines this pass's endorsement and counter-accusation codes. The main text uses the majority vote of the local models; its values for the same quantities are in Table C3.

{table(summary, {c: pct for c in ["Fraud claim", "Supports", "Rebut/mock", "Neutral", "Not fraud-related"]})}

**Table C2. Intercoder reliability (Krippendorff's α, nominal).** Coders: *llm* = provisional interactive LLM pass (Claude Opus 5.5, 2026-09-23; its stance codes mapped onto position); model names = local models. *Side* is supports versus rebuts or mocks, compared on posts both coders placed on a side. Within strata where nearly every item carries the same label (explicit fraud among explicit-phrase and most-engaged posts), α is uninformative and percent agreement is the relevant statistic.

{rel_text}

**Table C2b. Agreement within the local-model group (multi-coder Krippendorff's α).** The *majority_trio* coder in Tables C2 and C3 takes the label chosen by at least two of the three models, and is missing when all three differ.

{group_text}

**Table C3. Key coded findings under each coder** (main text §4.3–4.4 and Table 4). Shares of the most-engaged posts' retweets are among posts with a label from that coder. Rows on \"posts by coded accounts\" type each post's author from the account coding (profile, bio, followers) instead of the post text, for the posts whose author is among the 198 coded accounts; the main text uses these rows for author type.

{findings_text}
"""


def appendix_d():
    sal = pd.read_csv(PROCESSED / "salience.csv")
    labels = {
        "full_window|all": "Full window", "full_window|pre_election": "Pre-election", "full_window|post_election": "Post-election",
        "matched_T-30_T+25|all": "Matched window (T−30 to T+25)",
        "robust|exclude_top1_fraud_by_retweets": "Excl. top 1 fraud post (retweets)", "robust|exclude_top10_fraud_by_retweets": "Excl. top 10 fraud posts (retweets)",
        "robust|exclude_top100_fraud_by_retweets": "Excl. top 100 fraud posts (retweets)", "robust|exclude_top10_election_posts": "Excl. top 10 election posts",
        "robust|exclude_top100_election_posts": "Excl. top 100 election posts", "robust|specific_allegation_terms": "Specific-allegation terms only",
        "robust|fraud_incl_fraud_hashtags": "Hashtag-only fraud claims counted as fraud", "robust|anchor_only_denominator": "Anchor-only denominator",
        "robust|excluding_replies": "Excluding replies", "robust|covered_days_only|all": "Well-covered days only",
        "robust|covered_days_only|pre_election": "Well-covered days, pre-election", "robust|covered_days_only|post_election": "Well-covered days, post-election",
    }
    sal = sal[sal["subset"].isin(labels)].copy()
    sal["Variant"] = sal["subset"].map(labels)
    sal["order"] = sal["subset"].map({k: i for i, k in enumerate(labels)})
    sal = sal.sort_values(["cycle", "order"])[["cycle", "Variant", "election_posts", "fraud_share_posts", "salience_ratio_retweets", "salience_ratio_likes"]]
    sal.columns = ["Cycle", "Variant", "Election posts", "Fraud share of posts", "Retweet salience ratio", "Like salience ratio"]
    boot = pd.read_csv(PROCESSED / "bootstrap_ci.csv")
    boot["subset"] = boot["subset"].map({"full_window|all": "Full window", "covered_days_only|all": "Well-covered days only"})
    boot["statistic"] = boot["statistic"].map({"fraud_share_posts": "Fraud share of posts", "salience_ratio_retweets": "Retweet salience ratio",
                                               "salience_ratio_likes": "Like salience ratio"})
    boot["95% CI"] = [f"{a:.3f}–{b:.3f}" for a, b in zip(boot["ci_low"], boot["ci_high"])]
    boot = boot[["cycle", "subset", "statistic", "estimate", "95% CI"]]
    boot.columns = ["Cycle", "Sample", "Statistic", "Estimate", "95% CI"]
    conc = pd.read_csv(PROCESSED / "engagement_concentration.csv")
    conc["set"] = conc["set"].map({"fraud_posts": "Fraud posts", "all_election_posts": "All election posts"})
    conc = conc[["cycle", "set", "metric", "posts", "zero_share", "top10_share", "top100_share", "top1pct_share", "posts_to_50pct", "gini"]]
    conc.columns = ["Cycle", "Posts", "Metric", "n", "Share with zero", "Top 10 share", "Top 100 share", "Top 1% share", "Posts for 50%", "Gini"]
    per = pd.read_csv(PROCESSED / "persistence.csv")
    per.columns = ["Metric", "Numerator", "Denominator", "Value"]
    bench = pd.read_csv(PROCESSED / "benchmarks.csv")
    elites = bench[bench["analysis"] == "account_elites"].copy()
    elites["subset"] = elites["subset"].map({"fraud_posts": "Fraud posts", "all_election_posts": "All election posts"})
    elites["elite_definition"] = elites["elite_definition"].map({"volume_elite": "Volume elite", "attention_elite": "Attention elite"})
    elites = elites[["cycle", "subset", "elite_definition", "accounts", "elite_accounts", "elite_share_of_posts",
                     "elite_share_of_retweets", "overlap_with_other_elite_set"]]
    elites.columns = ["Cycle", "Posts", "Elite set", "Accounts", "Elite accounts", "Share of posts", "Share of retweets",
                      "In both elite sets"]
    matched = bench[bench["analysis"].str.startswith("post_concentration")].copy()
    matched["analysis"] = matched["analysis"].map({
        "post_concentration": "Full corpus", "post_concentration_subsample_median": "Subsample, median",
        "post_concentration_subsample_2.5%": "Subsample, 2.5th percentile", "post_concentration_subsample_97.5%": "Subsample, 97.5th percentile"})
    matched = matched[["cycle", "analysis", "posts", "posts_to_50pct", "top10_share", "top100_share", "top1pct_share", "gini"]]
    matched.columns = ["Cycle", "Sample", "Fraud posts", "Posts for 50%", "Top 10 share", "Top 100 share", "Top 1% share", "Gini"]
    return f"""## Appendix D. Robustness

Salience ratio = fraud share of election retweets (likes) ÷ fraud share of election posts. "Well-covered days" are days with at least 1,000 original election posts (all 91 days in 2020; 38 of 54 days in 2024). Bootstrap intervals use a Poisson bootstrap over posts with 200 replicates.

**Table D1. Salience variants**

{table(sal, {"Election posts": count, "Fraud share of posts": pct, "Retweet salience ratio": ratio, "Like salience ratio": ratio})}

**Table D2. Bootstrap 95% intervals**

{table(boot, {"Estimate": lambda v: f"{v:.3f}"})}

**Table D3. Concentration of engagement**

{table(conc, {"n": count, "Share with zero": pct, "Top 10 share": pct, "Top 100 share": pct, "Top 1% share": pct, "Gini": lambda v: f"{v:.3f}"})}

**Table D4. Persistence metrics.** Account metrics match accounts by numeric user ID; baselines compare fraud-posting accounts with accounts that posted only other election content.

{table(per, {"Numerator": count, "Denominator": count, "Value": lambda v: f"{v:.3f}"})}

**Table D5. Account elites in fraud talk and in election talk generally.** The top-1% volume and attention elite definitions used for fraud-posting accounts (main text §3.4) applied to all election-posting accounts (`analysis/benchmarks.py`).

{table(elites, {"Accounts": count, "Elite accounts": count, "Share of posts": pct, "Share of retweets": pct, "In both elite sets": count})}

**Table D6. Post-level concentration at equal corpus size.** Counts of posts (posts for 50%, top 10, top 100) depend on corpus size, so the 2020 fraud posts are subsampled without replacement to the size of the 2024 fraud corpus (200 draws).

{table(matched, {"Fraud posts": count, "Posts for 50%": lambda v: f"{v:.0f}", "Top 10 share": pct, "Top 100 share": pct, "Top 1% share": pct, "Gini": lambda v: f"{v:.3f}"})}
"""


def appendix_e():
    cov = pd.read_csv(PROCESSED / "coverage.csv")
    cov = cov[["cycle", "window_start", "window_end", "files_processed", "files_with_read_errors", "raw_records_read", "retweets_excluded",
               "in_window_original_posts", "election_posts_after_dedup", "duplicate_rows_removed", "days_observed", "missing_days"]]
    cov.columns = ["Cycle", "Window start", "Window end", "Files", "Files truncated at source", "Records read", "Retweets excluded",
                   "Original posts in window", "Election posts (deduplicated)", "Duplicates removed", "Days observed", "Missing days"]
    daily = pd.read_csv(PROCESSED / "daily_coverage.csv")
    thin = daily[daily["election_posts"] < 1000]
    summary = daily.groupby("cycle")["election_posts"].agg(["min", "median", "max"]).reset_index()
    summary.columns = ["Cycle", "Min posts/day", "Median posts/day", "Max posts/day"]
    thin_text = "; ".join(f"{d} ({int(n):,})" for d, n in zip(thin["date"], thin["election_posts"])) or "none"
    return f"""## Appendix E. Coverage

**Table E1. Archive coverage and processing**

{table(cov, {c: count for c in ["Files", "Files truncated at source", "Records read", "Retweets excluded", "Original posts in window", "Election posts (deduplicated)", "Duplicates removed"]})}

**Table E2. Daily original election posts**

{table(summary, {"Cycle": count, **{c: count for c in ["Min posts/day", "Median posts/day", "Max posts/day"]}})}

**Thinly covered days** (fewer than 1,000 original election posts): {thin_text}.
"""


def main():
    parts = [
        "# Online Supplement\n\n*Volume From the Many, Attention From the Few: Election-Fraud Discourse on Twitter/X Across the 2020 and 2024 U.S. Presidential Elections*\n\n"
        "<!-- Generated by analysis/supplement.py from analysis/processed/. Edit the script, not this file; rerun after any pipeline change. -->\n",
        appendix_a(), appendix_b(), appendix_c(), appendix_d(), appendix_e(),
    ]
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

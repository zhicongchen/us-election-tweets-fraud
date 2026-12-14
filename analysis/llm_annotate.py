"""Reproducible LLM annotation with local open-weight models served by Ollama.

The provisional codes in processed/llm_coding/ came from an interactive session
and cannot be re-run exactly. This script codes the same items with local
models through the Ollama HTTP API, using a fixed, versioned codebook prompt, a
JSON schema, greedy decoding (temperature 0, fixed seed), and thinking turned
off. Every output row records the model tag, the model's digest, the Ollama
version, and the prompt version, so the pass can be reported and replicated
(Appendix C). Each model is an independent coder; compare them with
reliability.py. The script never touches the human_* columns.

Codebook 2026-10-20 asks one fraud question per post, the author's position
toward any U.S. election-fraud claim in it (no_claim when there is none), so a
post's fraud-claim code (explicit_fraud = position is not no_claim) and its
stance cannot contradict each other. The 2026-10-02 version asked whether the
post was a fraud claim and the author's position separately, and two models
coded many rebuttals as "not a fraud claim"; it also asked who was accused,
which the paper does not use. Earlier outputs are kept in subfolders of
processed/llm_local/.

Requires a running Ollama server (default http://localhost:11434) with the
models pulled. Models run one after another, so only one is loaded in GPU
memory at a time.

Run from the project root:
    python analysis/llm_annotate.py --dry-run                        # print the prompts; no model call
    python analysis/llm_annotate.py --limit 10                       # quick test with both default models
    python analysis/llm_annotate.py                                  # full run (resumes if interrupted)
    python analysis/llm_annotate.py --model qwen3.8:latest --which posts
Outputs: analysis/processed/llm_local/{posts,accounts}_<model>.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

CODES_DIR = Path(__file__).resolve().parent
PROMPT_VERSION = "codebook-2026-10-20"
DEFAULT_MODELS = ["qwen3.8:latest", "qwen3.5:9b", "glm-4.7-flash:latest", "gemma4:latest"]
OPTIONS = {"temperature": 0, "seed": 20260924, "num_ctx": 8192}

CODEBOOK = """You are coding social media posts for a peer-reviewed study of election-fraud discourse on Twitter/X around the 2020 and 2024 U.S. presidential elections. Code each item strictly by the definitions below. Judge what the author communicates, including sarcasm and irony; do not judge whether a claim is true.

position: does the post involve a claim that fraud, rigging, theft, or illegal ballots occurred or will occur in a U.S. election, and if so, what is the author's own position toward that claim? A post involves such a claim when it makes, insinuates, repeats, reports, discusses, rebuts, or mocks one, including through hashtags such as #StopTheSteal or #VoterFraud. It does not matter who is accused.
- supports: the author asserts, insinuates, or agrees that the fraud happened or is happening (slogans such as "Stop the Steal" used approvingly count).
- rejects_or_mocks: the author denies, debunks, or ridicules the fraud claim or the people making it. Such posts are about a fraud claim even though the author rejects it.
- neutral_report: the author reports a claim, lawsuit, or investigation without taking a position.
- unclear: the post involves a fraud claim, but the author's position cannot be determined.
- no_claim: the post involves no claim of fraud in a U.S. election. Complaints about election administration that do not suggest wrongdoing (for example, slow counting), and claims about elections outside the United States, are no_claim. Calls for election-integrity measures (voter ID, paper ballots, poll watchers, audits) are no_claim unless the post asserts or insinuates that fraud occurred or will occur; code such posts under integrity instead.

integrity (true/false): the post is about the integrity, security, administration, or counting of U.S. elections (ballots, audits, voter rolls, drop boxes, poll watchers, certification, fraud claims). Routine voting logistics ("I mailed my ballot"), prosecutions of candidates, and non-election uses of words such as "audit" or "integrity" are false.

Examples:
- "Democrats are stealing the election in Bucks County. STOP THE STEAL" -> position supports.
- "Trump and the GOP rigged this election" -> position supports.
- "Trump's voter fraud claims are baseless; he lost every case" -> position rejects_or_mocks.
- "Imagine believing dead people voted in Michigan lmao" -> position rejects_or_mocks.
- "The Trump campaign filed a voter fraud lawsuit in Nevada" -> position neutral_report.
- "Still counting in Arizona, results expected Friday" -> position no_claim.
- "We need voter ID and poll watchers in every county" -> position no_claim (integrity true).
- "We need voter ID because Democrats cheat with illegal votes" -> position supports.

author_type, for the account (use the handle, name, bio, and follower count; use general knowledge of well-known accounts; do not guess beyond the evidence):
- P (political elite): elected official, candidate, campaign, party committee, or senior government political actor (including White House and campaign press secretaries and spokespeople).
- M (media elite): journalist, news organization, pundit, or political media personality.
- I (institutional actor): election office, court, watchdog, fact-checker, civic NGO, public agency, or official institutional account.
- V (movement or influencer elite): advocacy group, movement organizer, high-profile activist, celebrity, or high-follower partisan commentator, aggregator, or fan account.
- O (ordinary user): an account that is none of the above.
- U (unclear): insufficient information.

Answer with a JSON object only. Give a one-sentence rationale."""

POSITIONS = ["supports", "rejects_or_mocks", "neutral_report", "unclear", "no_claim"]
POST_SCHEMA = {
    "type": "object",
    "properties": {
        "position": {"type": "string", "enum": POSITIONS},
        "integrity": {"type": "boolean"},
        "author_type": {"type": "string", "enum": ["P", "M", "I", "V", "O", "U"]},
        "rationale": {"type": "string"},
    },
    "required": ["position", "integrity", "author_type", "rationale"],
}
ACCOUNT_SCHEMA = {
    "type": "object",
    "properties": {
        "author_type": {"type": "string", "enum": ["P", "M", "I", "V", "O", "U"]},
        "rationale": {"type": "string"},
    },
    "required": ["author_type", "rationale"],
}


def post_prompt(row):
    return (
        f"Election cycle: {row['cycle']}\n"
        f"Author handle: @{row.get('handle') or 'unknown'}\n"
        f"Post text:\n<<<\n{row['text']}\n>>>\n\n"
        "Code this post (position, integrity, author_type, rationale)."
    )


def account_prompt(row):
    followers = row.get("followers")
    followers = "unknown" if pd.isna(followers) else f"{int(followers):,}"
    return (
        f"Election cycle: {row['cycle']}\n"
        f"Handle: @{row.get('handle') or 'unknown'}\n"
        f"Display name: {row.get('display_name') or ''}\n"
        f"Bio: {row.get('description') or ''}\n"
        f"Followers: {followers}; verified or subscribed: {bool(row.get('verified'))}\n"
        f"Number of election-fraud posts in the corpus: {row.get('fraud_posts')}\n\n"
        "Code this account's author_type, with a one-sentence rationale."
    )


class Ollama:
    def __init__(self, host):
        self.host = host.rstrip("/")

    def version(self):
        return requests.get(f"{self.host}/api/version", timeout=10).json()["version"]

    def digest(self, model):
        for entry in requests.get(f"{self.host}/api/tags", timeout=10).json()["models"]:
            if entry["name"] == model:
                return entry["digest"]
        raise SystemExit(f"Model {model} is not pulled in Ollama (run: ollama pull {model})")

    def chat(self, model, prompt, schema, think):
        response = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "system", "content": CODEBOOK}, {"role": "user", "content": prompt}],
                "format": schema,
                "think": think,
                "stream": False,
                "options": OPTIONS,
                "keep_alive": "10m",
            },
            timeout=600,
        )
        response.raise_for_status()
        body = response.json()
        return json.loads(body["message"]["content"]), {
            "prompt_tokens": body.get("prompt_eval_count"),
            "output_tokens": body.get("eval_count"),
            "seconds": round(body.get("total_duration", 0) / 1e9, 2),
        }


def flush(done, rows, out_path):
    """Append newly coded rows to the output file (written every 25 items so a crash loses little)."""
    merged = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    return merged


def run(kind, frame, key_cols, prompt_fn, schema, out_path, ollama, model, provenance, args):
    done = pd.read_csv(out_path, dtype=str) if out_path.exists() else pd.DataFrame(columns=key_cols)
    done_keys = set(map(tuple, done[key_cols].astype(str).values))
    todo = frame[~frame[key_cols].astype(str).apply(tuple, axis=1).isin(done_keys)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"[{model}] {kind}: {len(done_keys)} already coded, {len(todo)} to code", flush=True)
    rows, started = [], time.time()
    for i, (_, row) in enumerate(todo.iterrows(), 1):
        record = {c: row[c] for c in key_cols}
        for attempt in range(3):
            try:
                parsed, meta = ollama.chat(model, prompt_fn(row), schema, args.think)
                record.update(parsed)
                record.update(meta)
                record["error"] = ""
                if "position" in parsed:
                    # One question answers both: a post involves a fraud claim unless its position is no_claim.
                    record["explicit_fraud"] = parsed["position"] != "no_claim"
                break
            except (requests.RequestException, json.JSONDecodeError, KeyError) as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(5 * (attempt + 1))
        record.update(provenance)
        rows.append(record)
        if len(rows) >= 25:
            done = flush(done, rows, out_path)
            rows = []
            rate = (time.time() - started) / i
            print(f"[{model}] {kind}: {i}/{len(todo)} coded, {rate:.1f}s per item, about {rate * (len(todo) - i) / 60:.0f} min left", flush=True)
    if rows:
        flush(done, rows, out_path)
    if len(todo):
        print(f"[{model}] {kind}: finished {len(todo)} items in {(time.time() - started) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--which", choices=["posts", "accounts", "both"], default="both")
    parser.add_argument("--model", action="append", help=f"Ollama model tag (repeatable). Default: {', '.join(DEFAULT_MODELS)}")
    parser.add_argument("--think", action="store_true", help="Enable the model's thinking mode (slower; off by default).")
    parser.add_argument("--limit", type=int, default=0, help="Code at most this many new items per sheet and model (0 = all).")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--processed-dir", type=Path, default=CODES_DIR / "processed")
    parser.add_argument("--dry-run", action="store_true", help="Print the system prompt and one prompt of each kind; no model call.")
    args = parser.parse_args()

    posts = pd.read_csv(args.processed_dir / "validation_sample.csv", dtype={"id": str})
    accounts = pd.read_csv(args.processed_dir / "account_coding_sheet.csv", dtype={"user_id": str})
    if args.dry_run:
        print(CODEBOOK, "\n\n---\n", post_prompt(posts.iloc[0]), "\n\n---\n", account_prompt(accounts.iloc[0]))
        return

    ollama = Ollama(args.host)
    out_dir = args.processed_dir / "llm_local"
    out_dir.mkdir(parents=True, exist_ok=True)
    ollama_version = ollama.version()
    for model in args.model or DEFAULT_MODELS:
        provenance = {
            "model": model,
            "model_digest": ollama.digest(model),
            "ollama_version": ollama_version,
            "think": args.think,
            "options": json.dumps(OPTIONS),
            "prompt_version": PROMPT_VERSION,
        }
        tag = model.replace(":", "_").replace("/", "_")
        if args.which in ("posts", "both"):
            run("posts", posts, ["cycle", "id"], post_prompt, POST_SCHEMA, out_dir / f"posts_{tag}.csv", ollama, model, provenance, args)
        if args.which in ("accounts", "both"):
            run("accounts", accounts, ["cycle", "user_id"], account_prompt, ACCOUNT_SCHEMA, out_dir / f"accounts_{tag}.csv",
                ollama, model, provenance, args)


if __name__ == "__main__":
    sys.exit(main())

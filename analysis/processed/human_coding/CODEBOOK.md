# Human Coding Instructions

Codebook version: `codebook-2026-10-20` (the automated coders' prompt without the integrity question, which the paper does not analyse, so human and model labels are comparable).

## Files

- `posts_coder1.csv`: all 833 posts, for coder 1. `posts_coder2.csv`: a random 20% for coder 2.
- `accounts_coder1.csv`: all 198 accounts, for coder 1. `accounts_coder2.csv`: a random 20% for coder 2.

Rows are shuffled. Do not look at the automated labels or at each other's sheets until both coders are finished. Code independently, then discuss disagreements only after reliability has been computed (`python analysis/reliability.py`).

## How to fill the post sheets

Fill only these columns; leave the others unchanged.

| Column | Allowed values |
|---|---|
| `position` | `supports`, `rejects_or_mocks`, `neutral_report`, `unclear`, `no_claim` |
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
You are coding social media posts for a peer-reviewed study of election-fraud discourse on Twitter/X around the 2020 and 2024 U.S. presidential elections. Code each item strictly by the definitions below. Judge what the author communicates, including sarcasm and irony; do not judge whether a claim is true.

position: does the post involve a claim that fraud, rigging, theft, or illegal ballots occurred or will occur in a U.S. election, and if so, what is the author's own position toward that claim? A post involves such a claim when it makes, insinuates, repeats, reports, discusses, rebuts, or mocks one, including through hashtags such as #StopTheSteal or #VoterFraud. It does not matter who is accused.
- supports: the author asserts, insinuates, or agrees that the fraud happened or is happening (slogans such as "Stop the Steal" used approvingly count).
- rejects_or_mocks: the author denies, debunks, or ridicules the fraud claim or the people making it. Such posts are about a fraud claim even though the author rejects it.
- neutral_report: the author reports a claim, lawsuit, or investigation without taking a position.
- unclear: the post involves a fraud claim, but the author's position cannot be determined.
- no_claim: the post involves no claim of fraud in a U.S. election. Complaints about election administration that do not suggest wrongdoing (for example, slow counting), and claims about elections outside the United States, are no_claim. Calls for election-integrity measures (voter ID, paper ballots, poll watchers, audits) are no_claim unless the post asserts or insinuates that fraud occurred or will occur.

Examples:
- "Democrats are stealing the election in Bucks County. STOP THE STEAL" -> position supports.
- "Trump and the GOP rigged this election" -> position supports.
- "Trump's voter fraud claims are baseless; he lost every case" -> position rejects_or_mocks.
- "Imagine believing dead people voted in Michigan lmao" -> position rejects_or_mocks.
- "The Trump campaign filed a voter fraud lawsuit in Nevada" -> position neutral_report.
- "Still counting in Arizona, results expected Friday" -> position no_claim.
- "We need voter ID and poll watchers in every county" -> position no_claim.
- "We need voter ID because Democrats cheat with illegal votes" -> position supports.

author_type, for the account (use the handle, name, bio, and follower count; use general knowledge of well-known accounts; do not guess beyond the evidence):
- P (political elite): elected official, candidate, campaign, party committee, or senior government political actor (including White House and campaign press secretaries and spokespeople).
- M (media elite): journalist, news organization, pundit, or political media personality.
- I (institutional actor): election office, court, watchdog, fact-checker, civic NGO, public agency, or official institutional account.
- V (movement or influencer elite): advocacy group, movement organizer, high-profile activist, celebrity, or high-follower partisan commentator, aggregator, or fan account.
- O (ordinary user): an account that is none of the above.
- U (unclear): insufficient information.

Answer with a JSON object only. Give a one-sentence rationale.
```

(The last line of the codebook is an instruction to the automated coders and does not apply to human coders.)

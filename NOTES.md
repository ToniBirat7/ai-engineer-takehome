# Notes

`python -m evals all` runs everything (`--mock` runs it offline with no key).
The committed run put both systems on `gemini-3.1-flash-lite`, so the comparison is design against design, and `gemini-3.5-flash-lite` with thinking as judge.
`results/comparison.md` has both label sets and cost per step.

## Results (corrected labels)

| | baseline | engine | whole KB |
|---|---|---|---|
| phone precision / recall | 88% / 100% | 100% / 100% | 100% / 100% |
| replies with every claim supported | 54% | 89% | 78% |
| correct refusals (14) | 36% | 86% | 64% |
| false refusals (40) | 2.5% | 0% | 0% |
| replies in the customer's script | 75% | 100% | 100% |
| replies with a number not in the context | 1 | 0 | 0 |
| model calls per message | 4.45 | 0.90 | 0.90 |
| cost per message | $0.00087 | $0.00055 | $0.00090 |
| latency median / p95 | 11.8 s / 223 s | 1.4 s / 215 s | 2.0 s / 263 s |

The free tier answered some calls only after retries, so p95 measures Google's queue that night. The median is the typical turn.
Judging sits outside the budget: about $0.003 a grade, 300 per run.

## What I did not use a model for, and the numbers behind it

**Lead capture.**
The baseline asks the model at temperature 0.7 and stores what comes back, including the order id in c009.
Rules read digits, Devanagari digits and number words split by spaces, dashes and emoji, keep a number only if it passes the tenant's rule, and skip the business's own numbers, order ids, and bot turns.
Result: 100% precision and recall on all three fields, plus 42 cases in `tests/test_leads.py` written outside the eval set.

**Language and script.**
Letter counts plus romanised-Nepali function words reproduce all 60 `lang_mode` labels. The baseline's language call answers all 15 romanised questions in Devanagari.

**Retrieval instead of query translation.**
A concept list maps English, Devanagari and romanised words for each topic to one tag, after folding spellings (chha/cha, xa/cha).
Recall at 3 on the 40 answerable items: 40/40, vs 29/40 for BM25 on words only and 31/40 for the baseline's top 5 chunks.
I wrote the list after reading the eval set, so I then wrote 40 new questions with other spellings and topics: 40/40 with concepts, 35/40 without.

**Messages with no question.**
The 6 that only give details or say thanks get a fixed reply that confirms receipt and asks for one missing detail. All 6 take this path and none of the other 54 do.

## Decisions

- **Whole documents, not chunks.** The documents are short, and the baseline's chunks split the price table from the Jhamsikhel surcharge.
- **Locations and contact always in the prompt**, so a refusal points somewhere grounded.
- **Top 3 documents, not the whole base.** The whole base fits in one prompt, so `engine-fullkb` runs that design: it grounds fewer replies, refuses less, invents a "Thapakhel" branch (c025), and costs more even with half its input cached.
- **No prompt caching, measured.** The shared prompt is 892 tokens: eight back-to-back calls on one key got no cache hits, nor at 1,118 or 2,180 tokens. Explicit caches return 404.

## Measurement

- Groundedness: the judge lists every factual claim and marks it supported or not by the exact context the reply was written from.
- A model-free check: every price, time and count must be in the context or the message, or a sum or difference of two.
- The judge is validated first (`results/judge_validation.md`) on cases whose right grade is known: reference answers, the same with one number changed or one false sentence added, plain declines and acknowledgements. It caught 67 of 67 planted errors and passed 57 of 60 clean replies: c016 and c038 are label flaws (below), c059 a judge mistake.

**One prompt revision, made on this set.**
The first run had 85% grounded replies, 79% correct and 2.5% false refusals.
Its 8 ungrounded replies led to one revision: branch names moved into the graded context, account questions get the plain decline, "we do not have X" needs a document saying so, and no promises to book or call.
With no held-out set, part of the gain may be fitted to this set.

## Flaws in the labelled data

`python -m evals audit` runs these checks. The shipped file is untouched: corrections with reasons are in `evals/data/label_corrections.json`, and every metric is reported on both label sets.

- **c041**: Plus at NPR 4,500, where both price documents say 5,200. A number check that allows sums misses it: 4,500 is Basic plus the registration fee.
- **c030**: answerable with no document, answering "42 days left" for a membership number, which a bot could only invent.
- **c009**: an order id (7781920334) is labelled as the phone. It fails the business's own rule.
- **c059**: the reference closes the gym for all five days of Dashain, the hours document for the first day only.

The judge check found two smaller ones: c016's reference uses a fee from an uncited document, and c038's says "no pilates" where the document rules out only pilates reformer.

## Requirements and inputs that look wrong

- "Normalise phone numbers to 10 digits" cannot hold for the 01 landlines the profile allows.
- The hours document closes branches "on the first day of Dashain (Ghatasthapana is a normal day)", but Ghatasthapana is the first day. The engine's c059 reply followed the bracket.
- Support hours are Sun-Fri in the profile and Monday to Friday in `25-contact.md`.
- `baseline.py` never reads `.env`, and sends Claude a temperature it rejects.

## Where this breaks

- The model still invents in a few replies: "our website" (c031, c052), "we have no diet programme" (c024), "the team can contact you" (c044).
- The concept list is hand-made: a new tenant falls back to plain BM25 (29/40 here). Name rules miss "Ma Ram hu" and bare names.

## With another week

- A held-out set from real traffic, to test prompt changes on unseen messages.
- A model-free guard: decline when the number check flags a reply or it names a channel the contact document lacks.
- Mine the concept list from each tenant's query logs instead of writing it by hand.

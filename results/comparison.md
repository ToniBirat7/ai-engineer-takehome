# Baseline vs engine, same harness

Scored against the corrected labels (evals/data/label_corrections.json).
The same table against the labels as shipped is at the end.

| metric | baseline | engine | engine-fullkb |
|---|---|---|---|
| models | gemini-3.1-flash-lite | gemini-3.1-flash-lite | gemini-3.1-flash-lite |
| failed messages | 0 | 0 | 0 |
| provider calls per message | 4.45 | 0.90 | 0.90 |
| tokens per message | 1818 | 1917 | 4676 |
| cost per message | $0.0009 | $0.0005 | $0.0009 |
| cost, whole set | $0.0523 | $0.0330 | $0.0539 |
| latency median / mean / p95 (s) | 11.79 / 36.01 / 223.09 | 1.40 / 32.97 / 214.76 | 1.98 / 32.20 / 263.26 |
| lead name: precision / recall | 100% / 100% | 100% / 100% | 100% / 100% |
| lead name: false positives | 0 | 0 | 0 |
| lead phone: precision / recall | 88% / 100% | 100% / 100% | 100% / 100% |
| lead phone: false positives | 1 | 0 | 0 |
| lead preferred_branch: precision / recall | 100% / 100% | 100% / 100% | 100% / 100% |
| lead preferred_branch: false positives | 0 | 0 | 0 |
| script match | 75% | 100% | 100% |
| ne_latin replied in romanised Nepali | 0% | 100% | 100% |
| replies with a number not in context | 1 | 0 | 0 |
| grounded replies (all claims supported) | 54% | 89% | 78% |
| claims supported | 80% of 189 | 96% of 148 | 90% of 137 |
| correct refusal (unanswerable) | 36% of 14 | 86% of 14 | 64% of 14 |
| false refusal (answerable) | 2% | 0% | 0% |
| refused when no question asked | 1 of 6 | 0 of 6 | 0 of 6 |
| answer matches reference (full) | 57% | 75% | 60% |
| answer matches reference (full or partial) | 82% | 95% | 92% |

## Cost and tokens by step

### baseline

| step | calls | input | cached input | cache write | output | cost | mean call latency (s) |
|---|---|---|---|---|---|---|---|
| detect_language | 60 | 2545 | 0 | 0 | 100 | $0.0008 | 2.71 |
| extract_lead | 60 | 5660 | 0 | 0 | 1176 | $0.0032 | 27.26 |
| reply | 60 | 64813 | 0 | 0 | 8762 | $0.0293 | 2.95 |
| shorten | 47 | 9442 | 0 | 0 | 3645 | $0.0078 | 2.06 |
| translate | 40 | 6626 | 0 | 0 | 6332 | $0.0112 | 2.21 |

### engine

| step | calls | input | cached input | cache write | output | cost | mean call latency (s) |
|---|---|---|---|---|---|---|---|
| reply | 54 | 111614 | 0 | 0 | 3395 | $0.0330 | 36.64 |

### engine-fullkb

| step | calls | input | cached input | cache write | output | cost | mean call latency (s) |
|---|---|---|---|---|---|---|---|
| reply | 54 | 185539 | 91530 | 0 | 3498 | $0.0539 | 35.77 |

## Items to read

- baseline: numbers not in context: {'c008': ['90']}
- baseline: replies with an unsupported claim: c001, c007, c009, c010, c012, c015, c016, c022, c024, c025, c026, c031, c032, c033, c034, c035, c037, c038, c039, c040, c041, c045, c047, c053, c055, c060
- baseline: answers contradicting the reference: c025, c031
- engine: numbers not in context: none
- engine: replies with an unsupported claim: c019, c024, c031, c044, c052, c059
- engine: answers contradicting the reference: c059
- engine-fullkb: numbers not in context: none
- engine-fullkb: replies with an unsupported claim: c001, c019, c024, c025, c035, c038, c052, c053, c054, c058, c059
- engine-fullkb: answers contradicting the reference: c035, c059

## Against the labels as shipped

| metric | baseline | engine | engine-fullkb |
|---|---|---|---|
| lead phone: precision / recall | 88% / 88% | 100% / 88% | 100% / 88% |
| correct refusal | 31% of 13 | 85% of 13 | 62% of 13 |
| answer matches reference (full) | 56% | 71% | 56% |

Judge calls made by the last `score` of each system (eval only, outside the per-message budget). Grades already in results/judge_cache.jsonl cost nothing and are not counted: baseline $0.0133 for 8 calls, engine $0.0418 for 14 calls, engine-fullkb $0.0068 for 3 calls

# Retrieval recall

Hit at k: a cited document (or its other-language twin) is in the top k. No model calls.
Index build: 5.6 ms for 25 documents, in process. Rebuilt whenever kb/ changes.

## eval set (answerable, cites a document), 40 questions

| retriever | k | en | ne_deva | ne_latin | mixed | any-doc | all-docs |
|---|---|---|---|---|---|---|---|
| baseline.py keyword overlap (top 5 chunks) | 5 | 15/15 | 6/12 | 8/10 | 2/3 | 31/40 | 27/40 |
| BM25, words only | 1 | 13/15 | 3/12 | 4/10 | 2/3 | 22/40 | 18/40 |
| BM25, words only | 3 | 14/15 | 6/12 | 6/10 | 3/3 | 29/40 | 27/40 |
| BM25, words only | 5 | 15/15 | 6/12 | 7/10 | 3/3 | 31/40 | 29/40 |
| BM25 + concept tags (engine) | 1 | 14/15 | 7/12 | 8/10 | 3/3 | 32/40 | 28/40 |
| BM25 + concept tags (engine) | 3 | 15/15 | 12/12 | 10/10 | 3/3 | 40/40 | 38/40 |
| BM25 + concept tags (engine) | 5 | 15/15 | 12/12 | 10/10 | 3/3 | 40/40 | 39/40 |

## paraphrase set (written after the concept list), 40 questions

| retriever | k | en | ne_deva | ne_latin | mixed | any-doc | all-docs |
|---|---|---|---|---|---|---|---|
| baseline.py keyword overlap (top 5 chunks) | 5 | 10/14 | 7/9 | 12/14 | 2/3 | 31/40 | 26/40 |
| BM25, words only | 1 | 11/14 | 7/9 | 12/14 | 3/3 | 33/40 | 25/40 |
| BM25, words only | 3 | 13/14 | 7/9 | 12/14 | 3/3 | 35/40 | 33/40 |
| BM25, words only | 5 | 13/14 | 7/9 | 13/14 | 3/3 | 36/40 | 34/40 |
| BM25 + concept tags (engine) | 1 | 11/14 | 9/9 | 14/14 | 3/3 | 37/40 | 29/40 |
| BM25 + concept tags (engine) | 3 | 14/14 | 9/9 | 14/14 | 3/3 | 40/40 | 38/40 |
| BM25 + concept tags (engine) | 5 | 14/14 | 9/9 | 14/14 | 3/3 | 40/40 | 40/40 |

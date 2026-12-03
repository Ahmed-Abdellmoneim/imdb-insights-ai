# Review search: retrieval benchmark

240 known-item questions about 120 review passages (one per movie, movies with at least 15 passages), written once by `qwen/qwen3.8-27b`. Recall@k: the source passage is in the top k. The agent shows the top 6, so recall@6 is the number that matters.

## Search within the movie (how the agent searches)

| questions | method | recall@1 | recall@3 | recall@6 (95% CI) | recall@10 | MRR |
|---|---|---|---|---|---|---|
| keyword | bm25 | 92% | 98% | **99%** (98%–100%) | 100% | 0.95 |
| keyword | vector | 68% | 87% | **92%** (86%–96%) | 97% | 0.78 |
| keyword | hybrid | 82% | 93% | **98%** (96%–100%) | 100% | 0.89 |
| keyword | reranked | 95% | 99% | **100%** (100%–100%) | 100% | 0.97 |
| paraphrase | bm25 | 9% | 22% | **39%** (31%–48%) | 45% | 0.19 |
| paraphrase | vector | 49% | 72% | **83%** (77%–90%) | 88% | 0.63 |
| paraphrase | hybrid | 17% | 42% | **67%** (58%–75%) | 82% | 0.36 |
| paraphrase | reranked | 42% | 69% | **85%** (78%–91%) | 93% | 0.58 |
| all | bm25 | 51% | 60% | **69%** (63%–75%) | 72% | 0.57 |
| all | vector | 59% | 80% | **88%** (83%–92%) | 92% | 0.71 |
| all | hybrid | 50% | 68% | **82%** (78%–87%) | 91% | 0.62 |
| all | reranked | 68% | 84% | **92%** (89%–96%) | 97% | 0.78 |

- Reranked vs bm25, recall@6: +23.3% (95% CI +17.5% to +29.2%, paired over the same questions).
- Reranked vs vector, recall@6: +5.0% (95% CI +0.4% to +9.6%, paired over the same questions).
- Reranked vs hybrid, recall@6: +10.0% (95% CI +5.4% to +14.6%, paired over the same questions).

## Search across all passages, movie title in the query (stress test)

| questions | method | recall@1 | recall@3 | recall@6 (95% CI) | recall@10 | MRR |
|---|---|---|---|---|---|---|
| keyword | bm25 | 68% | 79% | **89%** (83%–94%) | 93% | 0.76 |
| keyword | vector | 37% | 62% | **74%** (67%–82%) | 77% | 0.51 |
| keyword | hybrid | 58% | 77% | **84%** (78%–91%) | 92% | 0.70 |
| keyword | reranked | 70% | 88% | **94%** (90%–98%) | 96% | 0.79 |
| paraphrase | bm25 | 2% | 6% | **9%** (4%–14%) | 15% | 0.05 |
| paraphrase | vector | 11% | 22% | **33%** (25%–42%) | 38% | 0.20 |
| paraphrase | hybrid | 10% | 17% | **22%** (15%–30%) | 32% | 0.16 |
| paraphrase | reranked | 14% | 22% | **30%** (22%–38%) | 36% | 0.21 |
| all | bm25 | 35% | 42% | **49%** (43%–55%) | 54% | 0.40 |
| all | vector | 24% | 42% | **54%** (47%–60%) | 57% | 0.35 |
| all | hybrid | 34% | 47% | **53%** (47%–60%) | 62% | 0.43 |
| all | reranked | 42% | 55% | **62%** (56%–68%) | 66% | 0.50 |

- Reranked vs bm25, recall@6: +12.9% (95% CI +8.7% to +17.5%, paired over the same questions).
- Reranked vs vector, recall@6: +8.3% (95% CI +3.3% to +13.3%, paired over the same questions).
- Reranked vs hybrid, recall@6: +8.8% (95% CI +5.0% to +12.9%, paired over the same questions).

Reranking costs a median 0.52s per query on this machine's CPU.

## Question difficulty

Share of each question's content words that also appear in its passage (how much a keyword search can lean on):

- keyword: 49%
- paraphrase: 5%

Caveats: the questions are synthetic and each has one correct passage, although another review may answer it as well (that counts as a miss here, so recall is a lower bound). The agent rewrites a user's question into a search query first; the benchmark uses the question as is.

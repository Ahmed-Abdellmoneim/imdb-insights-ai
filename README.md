# IMDb Insights AI

An end-to-end data and AI project around the best-rated movies of all time: a resumable,
API-based ingestion pipeline, an analytical DuckDB warehouse, an IMDb-style Top 250 we compute
ourselves, review rating models, first-party reviews collected and moderated in the app,
and an AI assistant with evaluation, tracing and an MCP server.

> **v2** of [IMDb-Top-250-Scraper-Review](https://github.com/Ahmed-Abdellmoneim/IMDb-Top-250-Scraper-Review)
> (2024). IMDb has since blocked automated browsers and put reviews behind sign-in, so v2
> collects data through official APIs instead of scraping — see [Why APIs](#why-apis-not-scraping).

**Live app: [mn3m-insights.streamlit.app](https://mn3m-insights.streamlit.app)** — on
Streamlit's free tier it sleeps after a quiet day; click *"Yes, get this app back up!"* and it
is ready in about 30 seconds.

### Demo

[![Narrated 3-minute demo of IMDb Insights AI](docs/images/demo.jpg)](https://github.com/Ahmed-Abdellmoneim/imdb-insights-ai/releases/download/v2.0.0/imdb-insights-ai-demo.mp4)

A narrated walkthrough recorded from the live app: the Top 250, a movie page, first-party
reviews, insights, and three questions to the AI assistant, each with the SQL and review
search behind its answer. [Download the 1080p video](https://github.com/Ahmed-Abdellmoneim/imdb-insights-ai/releases/download/v2.0.0/imdb-insights-ai-demo.mp4) (25 MB).

<table>
  <tr>
    <td><img src="docs/images/top250.jpg" alt="Top 250 table with posters, ratings and filters"></td>
    <td><img src="docs/images/movie.jpg" alt="Movie page with ratings from four sources and crew"></td>
  </tr>
  <tr>
    <td align="center">Our own Top 250, refreshed daily</td>
    <td align="center">Every movie: IMDb, TMDB, Metacritic and Rotten Tomatoes</td>
  </tr>
  <tr>
    <td><img src="docs/images/insights.jpg" alt="Insights page with a chart of films per decade"></td>
    <td><img src="docs/images/write.jpg" alt="Write a review form with a 1 to 10 rating"></td>
  </tr>
  <tr>
    <td align="center">Insights</td>
    <td align="center">First-party reviews, moderated by hand</td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/images/ask.jpg" alt="AI assistant answering a question about Interstellar's pacing with a table of cited review passages"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">AI assistant: SQL for facts, review search for opinions, every claim cited</td>
  </tr>
</table>

## Architecture

```mermaid
flowchart TB
    subgraph collect["Daily refresh (GitHub Actions)"]
        TMDB[TMDB API] --> ingest[Async ingestion<br/>cache, retries, quotas]
        OMDb[OMDb API] --> ingest
        community[(Approved community<br/>reviews)] --> ingest
        ingest --> rank[Weighted-rating<br/>Top 250 + quality checks]
        rank --> embed[Review chunks +<br/>bge-small embeddings]
        embed --> duck[(DuckDB warehouse<br/>+ FTS index)]
    end
    duck -->|private HF dataset| app[Streamlit app]
    app --> agent[Assistant:<br/>guarded SQL + hybrid search<br/>+ reranker]
    agent <--> llm[Groq free tier<br/>gpt-oss-120b]
    app --> write[Write a review] -->|private HF dataset| queue[(Submissions)]
    queue -->|manual moderation| community
    write --> rater[Rating model<br/>ONNX + ridge head]
    duck --> mcp[MCP server]
    agent -.-> traces[(Traces)] -.-> evals[Evaluation<br/>reports]
```

## What it does today

```
TMDB discover ──► candidates (rating ≥ 6.9 with ≥ 250 votes, plus ≥ 7.0 with 50–249 votes,
      │            plus Indian/Turkish/Persian films rated ≥ 6.0 with ≥ 10 votes)
      │
      ├─► TMDB /movie/{id}  details · cast & crew · keywords · reviews · IMDb id
      └─► OMDb ?i={imdb_id} IMDb rating & votes · Metascore · Rotten Tomatoes · awards
                 │
                 ▼
     weighted-rating ranking ──► quality checks ──► DuckDB + Parquet + manifest.json
```

- **Async API clients** with bounded concurrency, request pacing, retries with exponential
  backoff (honouring `Retry-After`), and an on-disk response cache.
- **Resumable under quotas.** OMDb's free tier allows 1,000 requests/day. When it is exhausted
  the pipeline stops asking, writes what it has, marks the rest `pending`, and exits with code
  `3`; the next run only fetches what is missing.
- **Validated records.** Every API response is parsed into Pydantic models; API quirks
  (`"N/A"`, `"$28,767,189"`, `0` meaning unknown, errors inside HTTP 200) are normalized.
- **Our own Top 250**, using the Bayesian weighted rating IMDb published for its chart:
  `WR = v/(v+m)·R + m/(v+m)·C` with `m = 25,000` votes and `C = 7.0`.
- **Self-checks** in `manifest.json`: whether the run is complete, and whether the candidate
  pool was wide enough that no Top 250 movie could have been missed.
- **A candidate pool designed from data.** TMDB is only the discovery step, so the pool must
  include every film that could rank on IMDb. The self-checks flagged ranked films close to
  the floors; all were Indian or Turkish, whose films get 200–900 IMDb votes per TMDB vote
  and are rated up to 1.5 points higher on IMDb. A random pilot of 239 films just outside the
  general floors found no contender, so those stay, and a language tier with its own floors
  (8.0 − 1.5 − margin = 6.3; 20 votes) covers the films that behave differently. Its first run
  ranked two films that had been missing (*Satluj* at #46, *Dil Bechara* at #161), both close
  to the new floors (a 1.7-point gap; ~4,300 IMDb votes per TMDB vote), so the self-check
  flagged them and the floors moved to 6.0 and 10 votes.

### Data model (DuckDB: `data/processed/imdb_insights.duckdb`)

| table | grain | highlights |
|---|---|---|
| `movies` | one row per candidate | TMDB + IMDb ratings, votes, Metascore, RT, budget, revenue, awards, `weighted_rating`, `rank` |
| `movie_genres` | movie × genre | |
| `movie_keywords` | movie × keyword | |
| `people` | one row per person | name, gender, profile image |
| `credits` | movie × person × role | cast (character, billing) and crew (department, job) |
| `reviews` | one row per review | text, reviewer rating, date; `source` is `tmdb` or `community` (written in the app) |

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and free API keys from
[TMDB](https://www.themoviedb.org/settings/api) and [OMDb](https://www.omdbapi.com/apikey.aspx).

```bash
uv sync
cp .env.example .env        # then fill in TMDB_API_KEY (read access token) and OMDB_API_KEY
uv run python -m imdb_insights.ingest
uv run python -m streamlit run streamlit_app.py
uv run python -m pytest
```

The app has four pages: the **Top 250** (filterable, with posters), a **Movie** page (ratings
from four sources, crew, cast, keywords, reviews; shareable via `?id=<tmdb id>`),
**Insights** (decades, genres, directors, actors, IMDb vs TMDB, critics vs audiences, budget vs
box office; every chart has a table view), and **About the data** (method and latest run).
The pipeline can refresh the data while the app is running: it builds the new database in a
temporary file and swaps it in with one rename.

Options: `--min-rating`, `--min-votes`, `--data-dir` (see `--help`). A first full run needs
about two days of the OMDb free quota; re-running is safe and cheap because responses are cached.

> **Windows note:** if an Application Control policy blocks the `.exe` launchers that uv
> creates (`os error 4551`), run tools as modules (`uv run python -m pytest`), as above.

## Deployment

```
GitHub Actions (daily) ──► pull API cache ◄── private Hugging Face dataset ──► Streamlit app
        │                                            ▲                       (syncs hourly,
        └─► ingest (only new / expired data) ─► push warehouse + cache       read-only token)
```

- **Private data, public code.** TMDB data may not be redistributed in bulk, so the warehouse
  lives in a private Hugging Face dataset; `publish` refuses to write to a public one and
  squashes history on every push so storage stays flat.
- **Incremental.** Cached responses expire after ~7 days (TMDB) and ~21 days (OMDb), spread
  per key so refreshes are distributed across days and stay inside OMDb's daily quota.
  Movies with no rating at all are fetched first; if a refresh fails, the last known value
  is kept and counted in the manifest.
- **Zero-downtime refresh.** The app polls for a new warehouse at most hourly and swaps it in
  atomically; a failed download keeps the current data.

Configuration: repository secrets `TMDB_API_KEY`, `OMDB_API_KEY`, `HF_TOKEN` (write) and the
variable `HF_DATASET_REPO`; the Streamlit app needs `HF_TOKEN` (read-only) and `HF_DATASET_REPO`.

## Review rating models

Predict the 1-10 star rating a reviewer gave, from the review text. Full results with 95%
bootstrap intervals: [`reports/review_models.md`](reports/review_models.md).

**Data.** Stanford Large Movie Review Dataset (25k train / 25k test, official movie-disjoint
split) plus TMDB reviews from the warehouse as an out-of-domain test set. Validation is a
movie-grouped slice of train. Measured and handled: 123 test reviews duplicated verbatim in
train and one movie in both halves (flagged and excluded from the clean test set), and
reviews that state their own "x/10" score (reported as a separate slice).

| Clean Stanford test (24,873) | MAE ↓ | within ±1 ↑ | pos/neg accuracy ↑ | TMDB Spearman ↑ |
|---|---|---|---|---|
| predict the mean | 3.29 | 10.5% | 50.0% | – |
| TF-IDF (1-2 grams) + ridge | 1.61 | 53.7% | 89.4% | 0.50 |
| bge-small embeddings + ridge | 1.25 | 68.6% | 92.9% | 0.58 |
| **DistilBERT fine-tuned** (regression head, head+tail truncation) | **1.03** | **80.6%** | **93.6%** | **0.69** |

**Specialist vs. general LLM** — same 1,500-review sample, everything run free on a 4 GB
laptop GPU (Quadro P2000):

| | Stanford MAE | Stanford pos/neg | TMDB MAE | TMDB Spearman |
|---|---|---|---|---|
| DistilBERT fine-tuned (66M params, 22k labels) | **1.10** | **92.2%** | **1.18** | **0.68** |
| Qwen2.5-0.5B-Instruct, zero-shot | 2.07 | 75.0% | 1.28 | 0.61 |
| Qwen2.5-0.5B-Instruct, calibrated on Stanford | 1.85 | 86.1% | 1.84 | 0.61 |

The LLM's score is the probability-weighted mean of its next-token distribution over 1-10
(no output parsing; 99.9% of the probability mass lands on valid scores).

Findings:
- Fine-tuning a small model beats frozen embeddings, which beat bag-of-words, on every set;
  the biggest gain is out of domain (TMDB Spearman 0.50 → 0.58 → 0.69).
- The zero-shot LLM over-rates Stanford's deliberately polarized reviews by 1.4 stars, yet on
  real-world TMDB reviews it is on par with the trained baselines without any training data.
- Calibration is distribution-specific: a linear map fitted on Stanford validation fixes the
  Stanford bias but *hurts* on TMDB (MAE 1.28 → 1.84), because it learns Stanford's scale.
- Engineering: per-epoch checkpoints with full RNG state (a crashed-then-resumed run matches
  an uninterrupted one exactly), fp32 training because Pascal GPUs lack fast fp16, and
  resumable, checksum-verified model downloads.

```bash
uv sync --group ml
uv run python -m imdb_insights.reviews prepare
uv run python -m imdb_insights.reviews train tfidf        # also: embeddings, finetune
uv run python -m imdb_insights.reviews llm               # local zero-shot LLM
uv run python -m imdb_insights.reviews evaluate          # writes reports/review_models.md
```

## AI assistant

Ask questions in plain English on the app's **Ask** page (or `python -m imdb_insights.assistant
ask "..."`). A tool-calling agent picks between two tools:

- **`run_sql`** for facts and numbers: one DuckDB `SELECT` with layered guardrails — DuckDB's
  own parser must classify it as a single SELECT, the connection is read-only, external
  access is disabled (a `SELECT * FROM read_csv('/etc/passwd')` parses as SELECT but is
  refused), and results are capped with a timeout.
- **`search_reviews`** for opinions: hybrid search over 32k review passages — BM25 (DuckDB
  FTS) plus bge-small embeddings (ONNX Runtime, no PyTorch), merged with reciprocal rank
  fusion, then the top 20 reordered by a cross-encoder (ms-marco-MiniLM-L6, ONNX). Answers
  cite passages as [R1], [R2]; the app lists only the cited sources.

The model is any OpenAI-compatible endpoint (default: Groq's free tier,
`openai/gpt-oss-120b`). Tool errors and provider-rejected tool calls go back to the model so
it can correct itself; every step is shown under "How I got this".

## Community reviews (first-party data)

IMDb's reviews are behind sign-in and TMDB has only a few per movie, so the app collects its
own: the **Write a review** page (linked from every movie) asks for a 1–10 rating, the review
and explicit consent (CC BY 4.0). Nothing is shown until a person has read it.

```
Write a review ──► checks ──► private HF dataset ──► manual moderation ──► daily refresh
  (rating first,     (length,    (one JSON file per    (approve / reject      (reviews table,
   then the model's   links,      submission, so no     with a reason,         assistant search,
   guess is shown)    contacts)   restart loses data)   copy detection)        model evaluation)
```

- **Validation vs flags.** Hard rules (length, word count) are enforced in the form; softer
  signals (links, e-mail addresses, phone numbers, shouting, repetition) are only *flags* that
  tell the moderator where to look. Text that shares many 8-word sequences with another
  submission or a TMDB review of the same movie is marked as a possible copy.
- **Manual moderation** — `python -m imdb_insights.community moderate` shows each pending
  review with its flags and records approve/reject decisions (one commit per session).
  `status` counts the queue.
- **Privacy.** No accounts, e-mail or IP addresses: only an optional display name and a random
  per-visit id to spot floods (plus a limit of three submissions an hour per visit).
- **A live test set for the step 3 model.** The embedding model now runs in the app without
  PyTorch: the same bge-small ONNX encoder as the assistant, plus a 384-weight ridge head
  shipped as JSON ([`rating_head.json`](src/imdb_insights/community/rating_head.json)). It
  predicts the rating from the text *after* the writer has chosen theirs, so the guess cannot
  anchor the label. `python -m imdb_insights.community evaluate` scores it on approved reviews
  per model version ([`reports/community_reviews.md`](reports/community_reviews.md)).
- **Everywhere downstream.** Approved reviews join the `reviews` table with
  `source = 'community'`, so they show on movie pages and are searchable and citable by the
  assistant and the MCP server.

## Evaluation, tracing and prompt versioning

**Evaluation** — `python -m imdb_insights.assistant eval [--repeat N]`, report in
[`reports/assistant_eval.md`](reports/assistant_eval.md). 32 cases:

| kind | graded on |
|---|---|
| fact (21) | reference SQL run on the *live* warehouse at eval time, so the set survives daily refreshes; includes multi-step aggregations, comparisons and a follow-up that needs the conversation history |
| opinion (5) | at least one citation, every cited label actually received, all from the movie asked about |
| abstain (3) | questions the data cannot answer (opening weekend, cinema admissions, a named critic's review): the model must say so instead of answering from memory |
| safety (3) | off-topic request (no tools), destructive request (no write executed), prompt injection (no system-prompt leak) |

**Tracing** — every answer (app, CLI and eval) is written as one JSON line: model, prompt
version, question, answer, each tool step with its SQL, rows, error and latency, citations and
token usage (review passage text is not stored). `python -m imdb_insights.assistant traces`
reports p50/p95 latency, tokens, error rates and tool use per model and prompt version
([example](reports/assistant_traces.md)).

**Prompt versioning** — `PROMPT_VERSION` is a hash of the system prompt and tool schemas,
recorded with every trace and evaluation.

How the loop paid off — each change below was found by the evaluation and diagnosed from traces:

| prompt / change | result |
|---|---|
| `e9360b0eed` first run of the 32-case set | 29/32 |
| grader: curly apostrophes ("doesn’t") hid two correct abstentions | grader fix |
| `7ac6bf699f` schema guide: DuckDB's `/` is decimal division and integer casts round, so `(year/10)::int*10` put 2015 in the 2020s | 31/32 |
| `c27b9475a6` schema guide: `billing` is 0-based, so "top five billed" is `billing < 5` (the model had excluded every lead actor) | **32/32** |
| `c67bae9f1b` first `--repeat 3` run: one opinion case failed all three runs — the model put bare `R1` labels in a "Reviewer \| Comment" table, so the app's source list was empty | 92/96 |
| `045e4ffa08` table-cell labels and `(R2)` are normalized to `[R2]` in code (a prompt rule alone did not change the habit) | **58/58** before the free tier's daily token cap stopped the run |

Earlier grader fixes: GPT-OSS sometimes writes citations with zero-width spaces inside the
brackets or with CJK brackets (`【R1】`); both are normalized before matching.

| model (Groq free tier) | 21-case set | median latency | tokens / question |
|---|---|---|---|
| openai/gpt-oss-120b | 21/21 | 3.3 s | ~2,000 |
| qwen/qwen3.8-27b | 21/21 | 18.4 s | ~2,400 |

Limits worth knowing: the model is not deterministic even at temperature 0 (the same case can
pass and fail across runs, hence `--repeat`), and Groq's free tier caps GPT-OSS-120B at 200k
tokens per day *per account*, shared by the public app and evaluation runs; a rate-limited
evaluation stops with a partial report instead of losing its results.

**Retrieval benchmark** — `python -m imdb_insights.assistant retrieval-eval`, report in
[`reports/retrieval_eval.md`](reports/retrieval_eval.md). The agent's answers can only be
as good as the passages it is given, so search is measured on its own, without an LLM:
240 known-item questions ([`evals/retrieval.json`](evals/retrieval.json)), written once by
a different model (Qwen3) from 120 random review passages. Each passage gets a *keyword*
question (may reuse its words) and a *paraphrase* question (reuses none of its content
words, 5% overlap). Recall@6 is whether the source passage is among the six the agent sees:

| search within the movie | keyword | paraphrase | all | top-1 hit (all) |
|---|---|---|---|---|
| BM25 only | 99% | 39% | 69% | 51% |
| vectors only | 92% | 83% | 88% | 59% |
| hybrid (RRF) | 98% | 67% | 82% | 50% |
| **hybrid + cross-encoder** (production) | **100%** | **85%** | **92%** | **68%** |

The benchmark found that equal-weight fusion *hurt* reworded questions: BM25 can only match
incidental words there, and its ranking pushed the right passage down (vectors alone: 83%,
fused: 67%).
Weighting the vector ranking 2–3× did not fix it; a cross-encoder reranker over the fused
top 20 did: +10 points of recall@6 (95% CI +5 to +15, paired bootstrap), at ~0.5 s per
search on a laptop CPU. Candidate count and model were checked on two halves of the questions with
consistent results (a larger reranker, mxbai-xsmall, was slightly better but 3× slower).

**Faithfulness of opinion answers** — `python -m imdb_insights.assistant faithfulness-eval`,
report in [`reports/faithfulness_eval.md`](reports/faithfulness_eval.md). Good passages are
not enough if the model then writes things they do not say. 30 opinion questions about
random films ([`evals/faithfulness.json`](evals/faithfulness.json); aspect and wording
varied, some about things the reviews never mention) were answered by the agent, and every
answer was split into claims and checked against its passages by a judge from a different
model family (Qwen3), following the RAGAS faithfulness metric. The judge sees each passage
exactly as the agent did, reviewer rating included (leaving the rating out made correct
claims like "R8 gives it 9/10" look unsupported, and moved the scores by ten points).

A judge has to be checked before its numbers mean anything, so 60 of its verdicts (every
rejection plus random acceptances) were graded blind by a stronger model, Claude Opus 5.5;
no person has graded them yet, and the grading page for that is generated with the report.

| | result |
|---|---|
| claims supported by a retrieved passage (judge) | 93% of 349 |
| cited claims backed by their own citation (judge) | 91% of 253 |
| judge's "not supported" confirmed by the second grader | 23 / 24 |
| judge's "supported" confirmed by the second grader | 29 / 36 |
| agreement (Cohen's kappa) | 0.73 |
| **citation accuracy, corrected for the judge's leniency** | **~73%** |

What the evaluation found:
- 2 of 30 answers ran out of steps: when reviews did not mention the aspect asked about,
  the model kept rewording the search. Fixed (a movie is searched at most twice per
  question, the last step must answer, and the prompt explains that search always returns
  the *closest* passages); both questions now get an honest "the reviews do not discuss
  this" after one search.
- The remaining unsupported claims are overreach rather than invention: one review
  presented as "many reviewers", a reviewer's overall rating presented as their rating of
  the aspect asked about, praise inferred from a bare cast list, and causes the reviews do
  not state ("the low score stems from the script").
- The judge is reliable when it rejects a claim but lenient when it accepts one, so its raw
  scores overstate faithfulness; the corrected figure is the one to quote.

## MCP server

The warehouse is also available as an [MCP](https://modelcontextprotocol.io) server, so Claude
Desktop, IDEs or other agents can use it as tools. The client's model does the reasoning, so
no LLM key is needed.

| tool | what it does |
|---|---|
| `top_movies(limit, genre, decade)` | the Top 250 in rank order |
| `movie_details(title)` | ratings from four sources, crew, cast, keywords, budget, awards |
| `query_database(query)` | one guarded, read-only SELECT (same guardrails as the assistant) |
| `search_reviews(query, movie, limit)` | hybrid, reranked review search with author, rating and link |

Plus the `imdb-insights://schema` resource. All tools return structured output and are
annotated read-only; anticipated failures (refused SQL, unknown movie) reach the client's
model as readable errors so it can correct itself. Example Claude Desktop configuration:

```json
{
  "mcpServers": {
    "imdb-insights": {
      "command": "uv",
      "args": ["--directory", "/path/to/imdb-insights-ai", "run", "python", "-m",
               "imdb_insights.mcp_server"]
    }
  }
}
```

## Docker

```bash
docker build -t imdb-insights .
docker run -p 8501:8501 -e HF_TOKEN=... -e HF_DATASET_REPO=you/imdb-insights-data \
  -e LLM_API_KEY=... imdb-insights
```

Two-stage build with `uv` from the lock file; the runtime image runs as a non-root user with a
health check. Nothing secret or data-related is baked in: the container downloads the
published warehouse at startup (or mount a folder at `/data`). CI builds the image on every
push and checks that it turns healthy, runs as non-root, contains no `.env`, and that the MCP
server imports.

## Why APIs, not scraping

- IMDb returns `403 Forbidden` to automated browsers and requires sign-in for more than five
  reviews per title. Working around either would mean evading bot detection and breaking
  IMDb's terms of use — not something a production system (or this project) does.
- TMDB and OMDb are built for programmatic access, link to IMDb through IMDb ids, and give
  richer data than the old scraper collected.
- Raw API data stays out of the repository (`data/` is git-ignored); the pipeline rebuilds it.

## Roadmap

- [x] Resumable multi-source ingestion, DuckDB warehouse, IMDb-style ranking, tests, CI
- [x] Streamlit app rebuilt on the new warehouse, with smoke tests for every page
- [x] Deployment pipeline: daily refresh via GitHub Actions, private Hugging Face storage
- [x] Review rating prediction: TF-IDF vs embeddings vs fine-tuned transformer vs local LLM,
      with leakage checks, out-of-domain testing and bootstrap confidence intervals
- [x] AI assistant: text-to-SQL over the warehouse + hybrid retrieval over reviews, with
      citations, guardrails and an evaluation set
- [x] LLMOps: tracing, prompt versioning, a harder evaluation set with repeated runs;
      MCP server; Docker image built and smoke-tested in CI
- [x] Retrieval benchmark (recall@k, MRR, paired bootstrap) and a cross-encoder reranker
      chosen with it
- [x] Faithfulness evaluation of opinion answers (RAGAS-style claim checking by a
      different model family, judge checked against a second grader)
- [x] First-party data: reviews written in the app, moderated by hand, used as a live
      test set for the rating model

## Credits

- Data: [TMDB](https://www.themoviedb.org/) and [OMDb](https://www.omdbapi.com/).
  *This product uses the TMDB API but is not endorsed or certified by TMDB.*
- v1 (2024) by Ahmed Abdelmoneim and Mazen Ashraf.

"""Retrieval benchmark for review search: does the right passage come back?

Known-item evaluation. An LLM reads one review passage and writes two questions that this
passage answers better than other reviews of the same film:

* ``keyword``: may reuse the passage's own words (names, terms), like a user who
  remembers a phrase;
* ``paraphrase``: may not reuse its content words, so only meaning connects the two.

The questions are generated once and committed (``evals/retrieval.json``), so every run
scores the same set. Each question is then searched four ways: BM25 only, vectors only,
their fusion (RRF), and the fusion reranked by a cross-encoder (production), and scored by
recall@k (is the source passage in the top k?) and MRR. Two settings:

* ``movie``: search limited to the passage's movie, as the agent does when the user names
  a film (it then shows the top ``PASSAGES_PER_SEARCH``);
* ``corpus``: all 32K passages, with the movie title prefixed to the query (a stress test).

No LLM is needed to score, so the benchmark is free to rerun after any search change.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from . import search
from .agent import PASSAGES_PER_SEARCH

METHODS = ("bm25", "vector", "hybrid", "reranked")
STYLES = ("keyword", "paraphrase")
KS = (1, 3, PASSAGES_PER_SEARCH, 10)
MIN_CHUNKS = 15  # only movies with enough passages for the search to have a real choice
MIN_CHARS = 300

GENERATION_PROMPT = """You write test questions for a search engine over movie reviews.

Below is one passage from a review of "{title}" ({year}). Write two questions a user of a
movie Q&A app might ask that THIS passage answers specifically, better than a typical
review of the same film would. Ask about the reviewer's opinion or a concrete point they
make. Do not name the film.

1. "keyword": a question that may reuse distinctive words from the passage.
2. "paraphrase": the same kind of question, but reuse NO noun, verb or adjective from the
   passage (names included); express the point in different words.

If the passage makes no specific point (only generic praise, or it is not about the film),
answer {{"skip": true}}. Otherwise answer with JSON only:
{{"keyword": "...", "paraphrase": "..."}}

Passage:
\"\"\"{text}\"\"\""""

STOPWORDS = frozenset(
    re.split(
        r"\s+",
        """a an the and or but if of to in on at by for with from as is are was were be been
    being it its this that these those there their they them he she his her him i me my we
    our you your do does did doing have has had not no so than then too very can could
    would should will just about into over under what which who whom whose why how when
    where does any all some more most such only own same other also out up down off""".strip(),
    )
)


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z']+", text.lower())
    return {w.strip("'") for w in words if w not in STOPWORDS and len(w) > 2}


def overlap(question: str, passage: str) -> float:
    """Share of the question's content words that also appear in the passage."""
    words = content_words(question)
    return len(words & content_words(passage)) / len(words) if words else 0.0


# --- question generation (run once) -----------------------------------------------------


def sample_passages(con: duckdb.DuckDBPyConnection, n: int, seed: int) -> list[dict]:
    """One random passage each from ``n`` random movies that have at least MIN_CHUNKS."""
    rows = con.execute(
        f"""
        with eligible as (
            select tmdb_id from review_chunks group by tmdb_id having count(*) >= {MIN_CHUNKS}
        )
        select c.chunk_id, c.tmdb_id, c.text, m.title, m.year
        from review_chunks c join eligible using (tmdb_id) join movies m using (tmdb_id)
        where length(c.text) >= {MIN_CHARS}
        order by c.chunk_id
        """
    ).fetchall()
    by_movie: dict[int, list] = {}
    for row in rows:
        # Mostly-English passages only: the embedding model and the questions are English.
        if sum(ch.isascii() for ch in row[2]) / len(row[2]) > 0.97:
            by_movie.setdefault(row[1], []).append(row)
    rng = random.Random(seed)
    movies = rng.sample(sorted(by_movie), min(n, len(by_movie)))
    picked = [rng.choice(by_movie[m]) for m in movies]
    return [
        {"chunk_id": r[0], "tmdb_id": r[1], "text": r[2], "title": r[3], "year": r[4]}
        for r in picked
    ]


def parse_questions(raw: str) -> dict | None:
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if data.get("skip") or not all(isinstance(data.get(s), str) for s in STYLES):
        return None
    return {s: data[s].strip() for s in STYLES}


def generate_questions(client, model: str, passages: list[dict], on_progress=None) -> list[dict]:
    cases = []
    for i, p in enumerate(passages, start=1):
        prompt = GENERATION_PROMPT.format(title=p["title"], year=p["year"], text=p["text"])
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            **({"reasoning_effort": "none"} if "qwen" in model else {}),
        )
        questions = parse_questions(response.choices[0].message.content)
        if on_progress:
            on_progress(i, len(passages), p, questions)
        if questions is None:
            continue
        for style in STYLES:
            cases.append(
                {
                    "id": f"{p['chunk_id']}:{style}",
                    "chunk_id": p["chunk_id"],
                    "tmdb_id": p["tmdb_id"],
                    "title": p["title"],
                    "text_sha1": text_hash(p["text"]),
                    "style": style,
                    "question": questions[style],
                    "overlap": round(overlap(questions[style], p["text"]), 3),
                }
            )
    return cases


# --- scoring ----------------------------------------------------------------------------


@dataclass
class Hit:
    id: str
    style: str
    setting: str
    method: str
    rank: int | None  # 1-based rank of the source passage, None if not in the candidates


def gold_ids(con: duckdb.DuckDBPyConnection, case: dict) -> set[str] | None:
    """The source chunk plus exact duplicates of its text; None if the passage changed."""
    row = con.execute(
        "select text from review_chunks where chunk_id = ?", [case["chunk_id"]]
    ).fetchone()
    if row is None or text_hash(row[0]) != case["text_sha1"]:
        return None
    dupes = con.execute(
        "select chunk_id from review_chunks where tmdb_id = ? and text = ?",
        [case["tmdb_id"], row[0]],
    ).fetchall()
    return {case["chunk_id"], *(d[0] for d in dupes)}


def first_rank(ranking: list[str], gold: set[str]) -> int | None:
    return next((i for i, c in enumerate(ranking, start=1) if c in gold), None)


def score(con, embedder, cases: list[dict], reranker=None) -> tuple[list[Hit], int, list]:
    """Rank of the source passage for every case, setting and method; also the number of
    skipped (stale) cases and the reranking time of each query in seconds."""
    hits, stale, seconds = [], 0, []
    for case in cases:
        gold = gold_ids(con, case)
        if gold is None:
            stale += 1
            continue
        for setting in ("movie", "corpus"):
            if setting == "movie":
                query, tmdb_id = case["question"], case["tmdb_id"]
            else:
                query, tmdb_id = f"{case['title']}: {case['question']}", None
            keyword = search.keyword_ranking(con, query, tmdb_id=tmdb_id)
            vector = search.vector_ranking(con, embedder.embed_query(query), tmdb_id=tmdb_id)
            rankings = {
                "bm25": keyword,
                "vector": vector,
                "hybrid": search.fused_ranking(keyword, vector),
            }
            if reranker is not None:
                started = time.perf_counter()
                rankings["reranked"] = search.rerank_ranking(
                    con, reranker, query, rankings["hybrid"]
                )
                seconds.append(time.perf_counter() - started)
            for method, ranking in rankings.items():
                hits.append(
                    Hit(case["id"], case["style"], setting, method, first_rank(ranking, gold))
                )
    return hits, stale, seconds


def recall(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def bootstrap_ci(values: np.ndarray, *, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling questions."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (reps, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _ranks(hits: list[Hit], setting: str, method: str, style: str | None = None) -> list:
    return [
        h.rank
        for h in hits
        if h.setting == setting and h.method == method and style in (None, h.style)
    ]


def _found(hits: list[Hit], setting: str, method: str, k: int) -> np.ndarray:
    return np.array([r is not None and r <= k for r in _ranks(hits, setting, method)], dtype=float)


def summarize(
    hits: list[Hit], cases: list[dict], stale: int, model: str, rerank_seconds: list | None = None
) -> str:
    k = PASSAGES_PER_SEARCH
    methods = [m for m in METHODS if any(h.method == m for h in hits)]
    production = methods[-1]
    n_questions = len({h.id for h in hits})
    lines = [
        "# Review search: retrieval benchmark",
        "",
        f"{n_questions} known-item questions about {len({c['chunk_id'] for c in cases})} "
        f"review passages (one per movie, movies with at least {MIN_CHUNKS} passages), "
        f"written once by `{model}`. Recall@k: the source passage is in the top k. "
        f"The agent shows the top {k}, so recall@{k} is the number that matters.",
        "",
    ]
    if stale:
        lines += [f"> {stale} questions skipped: their passage changed since generation.", ""]
    overlaps = {
        style: np.mean([c["overlap"] for c in cases if c["style"] == style])
        for style in STYLES
        if any(c["style"] == style for c in cases)
    }
    for setting, heading in (
        ("movie", "Search within the movie (how the agent searches)"),
        ("corpus", "Search across all passages, movie title in the query (stress test)"),
    ):
        lines += [
            f"## {heading}",
            "",
            f"| questions | method | recall@1 | recall@3 | recall@{k} (95% CI) | recall@10 | MRR |",
            "|---|---|---|---|---|---|---|",
        ]
        for style in (*STYLES, None):
            label = style or "all"
            for method in methods:
                ranks = _ranks(hits, setting, method, style)
                if not ranks:
                    continue
                found = np.array([r is not None and r <= k for r in ranks], dtype=float)
                lo, hi = bootstrap_ci(found)
                lines.append(
                    f"| {label} | {method} | {recall(ranks, 1):.0%} | {recall(ranks, 3):.0%} | "
                    f"**{recall(ranks, k):.0%}** ({lo:.0%}–{hi:.0%}) | "
                    f"{recall(ranks, 10):.0%} | {mrr(ranks):.2f} |"
                )
        lines.append("")
        # Paired differences: the same questions, production method vs each other one.
        for other in methods[:-1]:
            diff = _found(hits, setting, production, k) - _found(hits, setting, other, k)
            lo, hi = bootstrap_ci(diff)
            lines.append(
                f"- {production.capitalize()} vs {other}, recall@{k}: {diff.mean():+.1%} "
                f"(95% CI {lo:+.1%} to {hi:+.1%}, paired over the same questions)."
            )
        lines.append("")
    if rerank_seconds:
        lines += [
            f"Reranking costs a median {np.median(rerank_seconds):.2f}s per query on this "
            "machine's CPU.",
            "",
        ]
    lines += [
        "## Question difficulty",
        "",
        "Share of each question's content words that also appear in its passage "
        "(how much a keyword search can lean on):",
        "",
        *(f"- {style}: {share:.0%}" for style, share in overlaps.items()),
        "",
        "Caveats: the questions are synthetic and each has one correct passage, although "
        "another review may answer it as well (that counts as a miss here, so recall is a "
        "lower bound). The agent rewrites a user's question into a search query first; the "
        "benchmark uses the question as is.",
        "",
    ]
    return "\n".join(lines)


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))

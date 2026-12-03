"""Hybrid search over review passages: BM25 keywords + vector similarity, fused with RRF.

Keyword search finds exact names and phrases ("Hans Zimmer", "plot hole"); vector search
finds paraphrases ("the story drags" for "pacing is slow"). Reciprocal rank fusion merges
the two rankings without having to calibrate their very different score scales; an
optional cross-encoder (``reranker``) then reorders the fused top candidates.
All SQL here is fixed and parameterized: no model-written text is ever executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from .embedder import DIMENSIONS, Embedder

RRF_K = 60  # standard constant from Cormack et al. (2009)
CANDIDATES = 50  # taken from each ranking before fusion


@dataclass
class Movie:
    tmdb_id: int
    title: str
    year: int | None


def connect(db_path: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.execute("LOAD fts")
    except duckdb.IOException:
        # A fresh host (a rebuilt Streamlit Cloud container) has no extensions installed yet.
        con.execute("INSTALL fts")
        con.execute("LOAD fts")
    return con


def find_movie(con: duckdb.DuckDBPyConnection, title: str) -> Movie | None:
    """Best match for a title: exact (case-insensitive) first, then contains; most-voted wins."""
    row = con.execute(
        """
        select tmdb_id, title, year from movies
        where title ilike ? or original_title ilike ? or title ilike '%' || ? || '%'
        order by (lower(title) = lower(?)) desc, tmdb_votes desc nulls last
        limit 1
        """,
        [title, title, title, title],
    ).fetchone()
    return Movie(int(row[0]), row[1], row[2]) if row else None


def keyword_ranking(
    con: duckdb.DuckDBPyConnection,
    query: str,
    *,
    tmdb_id: int | None = None,
    limit: int = CANDIDATES,
) -> list[str]:
    """Chunk ids by BM25 score, best first (passages without any query term are left out)."""
    where, params = ("and tmdb_id = ?", [tmdb_id]) if tmdb_id is not None else ("", [])
    sql = f"""
        select chunk_id from (
            select chunk_id, tmdb_id, fts_main_review_chunks.match_bm25(chunk_id, ?) as score
            from review_chunks
        ) where score is not null {where}
        order by score desc limit {int(limit)}
    """
    return [r[0] for r in con.execute(sql, [query, *params]).fetchall()]


def vector_ranking(
    con: duckdb.DuckDBPyConnection,
    query_vector,
    *,
    tmdb_id: int | None = None,
    limit: int = CANDIDATES,
) -> list[str]:
    """Chunk ids by cosine similarity to an (already embedded) query, best first."""
    where, params = ("and tmdb_id = ?", [tmdb_id]) if tmdb_id is not None else ("", [])
    sql = f"""
        select chunk_id from review_chunks
        where true {where}
        order by array_cosine_similarity(embedding, ?::FLOAT[{DIMENSIONS}]) desc
        limit {int(limit)}
    """
    return [r[0] for r in con.execute(sql, [*params, list(map(float, query_vector))]).fetchall()]


def passage_texts(con: duckdb.DuckDBPyConnection, chunk_ids: list[str]) -> list[tuple]:
    return con.execute(
        "select chunk_id, text from review_chunks where chunk_id in (select unnest(?))",
        [chunk_ids],
    ).fetchall()


def rerank_ranking(con, reranker, query: str, fused: list[str]) -> list[str]:
    """The fused ranking with its top candidates reordered by the cross-encoder."""
    from .reranker import RERANK_CANDIDATES

    head, tail = fused[:RERANK_CANDIDATES], fused[RERANK_CANDIDATES:]
    texts = dict(passage_texts(con, head))
    return reranker.rerank(query, head, [texts[c] for c in head]) + tail


def rrf(*rankings: list[str]) -> dict[str, float]:
    """Reciprocal rank fusion scores (higher is better)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    return scores


def fused_ranking(*rankings: list[str]) -> list[str]:
    scores = rrf(*rankings)
    return sorted(scores, key=scores.get, reverse=True)


def hybrid_search(
    con: duckdb.DuckDBPyConnection,
    embedder: Embedder,
    query: str,
    *,
    k: int = 8,
    tmdb_id: int | None = None,
    reranker=None,
) -> pd.DataFrame:
    """Top ``k`` passages with their review and movie metadata, best first."""
    keyword = keyword_ranking(con, query, tmdb_id=tmdb_id)
    vector = vector_ranking(con, embedder.embed_query(query), tmdb_id=tmdb_id)
    scores = rrf(keyword, vector)
    ranking = sorted(scores, key=scores.get, reverse=True)
    if reranker is not None and ranking:
        ranking = rerank_ranking(con, reranker, query, ranking)
    top = ranking[:k]
    if not top:
        return pd.DataFrame()
    meta = con.execute(
        """
        select c.chunk_id, c.text, r.review_id, r.author, r.rating, r.url,
               m.tmdb_id, m.title, m.year
        from review_chunks c
        join reviews r using (review_id)
        join movies m on m.tmdb_id = c.tmdb_id
        where c.chunk_id in (select unnest(?))
        """,
        [top],
    ).df()
    meta["score"] = meta["chunk_id"].map(scores)  # fusion score (before any reranking)
    meta["rank"] = meta["chunk_id"].map({c: i for i, c in enumerate(top, start=1)})
    meta["in_keyword"] = meta["chunk_id"].isin(keyword)
    meta["in_vector"] = meta["chunk_id"].isin(vector)
    return meta.sort_values("rank").reset_index(drop=True)

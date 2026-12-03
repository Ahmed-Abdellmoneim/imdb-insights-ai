"""The retrieval benchmark: question parsing, ranking metrics and scoring on a tiny warehouse."""

from types import SimpleNamespace

import duckdb
import pytest
from test_assistant_search import PASSAGES, FakeEmbedder

from imdb_insights.assistant import retrieval_eval as rv
from imdb_insights.assistant import search
from imdb_insights.assistant.embedder import DIMENSIONS


@pytest.fixture
def con(tmp_path):
    path = tmp_path / "w.duckdb"
    with duckdb.connect(str(path)) as c:
        c.execute("create table movies (tmdb_id bigint, title varchar, year int)")
        c.execute("insert into movies values (1, 'Interstellar', 2014), (2, 'Heat', 1995)")
        c.execute(
            f"create table review_chunks (chunk_id varchar, review_id varchar, "
            f"tmdb_id bigint, chunk_no int, text varchar, embedding FLOAT[{DIMENSIONS}])"
        )
        for rid, tmdb_id, text in PASSAGES:
            c.execute(
                "insert into review_chunks values (?, ?, ?, 0, ?, ?)",
                [f"{rid}-0", rid, tmdb_id, text, FakeEmbedder._vec(text).tolist()],
            )
        c.execute("install fts; load fts")
        c.execute("pragma create_fts_index('review_chunks', 'chunk_id', 'text')")
    connection = search.connect(path)
    yield connection
    connection.close()


def case(chunk_id, tmdb_id, title, text, question, style="keyword"):
    return {
        "id": f"{chunk_id}:{style}",
        "chunk_id": chunk_id,
        "tmdb_id": tmdb_id,
        "title": title,
        "text_sha1": rv.text_hash(text),
        "style": style,
        "question": question,
        "overlap": rv.overlap(question, text),
    }


def test_parse_questions():
    assert rv.parse_questions('Sure! {"keyword": " a? ", "paraphrase": "b?"}') == {
        "keyword": "a?",
        "paraphrase": "b?",
    }
    assert rv.parse_questions('{"skip": true}') is None
    assert rv.parse_questions('{"keyword": "only one"}') is None
    assert rv.parse_questions("not json at all") is None


def test_overlap_ignores_stopwords():
    assert rv.overlap("Is the score by Hans Zimmer loud?", "Hans Zimmer's score") == pytest.approx(
        2 / 4  # score, hans, zimmer, loud -> score and hans match ("zimmer's" differs)
    )
    assert rv.overlap("the and of", "anything") == 0.0


def test_metrics():
    ranks = [1, 3, None, 8]
    assert rv.first_rank(["a", "b", "c"], {"c", "z"}) == 3
    assert rv.first_rank(["a"], {"z"}) is None
    assert rv.recall(ranks, 1) == 0.25
    assert rv.recall(ranks, 6) == 0.5
    assert rv.mrr(ranks) == pytest.approx((1 + 1 / 3 + 1 / 8) / 4)


def test_fused_ranking_rewards_agreement():
    assert search.fused_ranking(["a", "b"], ["b", "c"])[0] == "b"


def test_score_finds_the_source_and_skips_changed_passages(con):
    cases = [
        case("r2-0", 1, "Interstellar", PASSAGES[1][2], "Hans Zimmer"),
        case("r1-0", 1, "Interstellar", PASSAGES[0][2], "is the pacing slow", "paraphrase"),
        case("r3-0", 2, "Heat", "text that has since changed", "anything"),
    ]
    hits, stale, seconds = rv.score(con, FakeEmbedder(), cases)
    assert seconds == []
    assert stale == 1
    rank = {(h.id, h.setting, h.method): h.rank for h in hits}
    assert rank[("r2-0:keyword", "movie", "bm25")] == 1
    assert rank[("r1-0:paraphrase", "movie", "bm25")] is None  # no shared words
    assert rank[("r1-0:paraphrase", "movie", "vector")] == 1
    assert rank[("r1-0:paraphrase", "movie", "hybrid")] == 1

    report = rv.summarize(hits, cases[:2], stale, "some-model")
    assert "1 questions skipped" in report
    assert "| paraphrase | vector | 100% |" in report


def test_sample_passages_one_per_eligible_movie(con, monkeypatch):
    monkeypatch.setattr(rv, "MIN_CHUNKS", 2)
    monkeypatch.setattr(rv, "MIN_CHARS", 10)
    picked = rv.sample_passages(con, 5, seed=1)
    assert sorted(p["tmdb_id"] for p in picked) == [1, 2]
    assert picked == rv.sample_passages(con, 5, seed=1)  # reproducible


def test_generate_questions_keeps_both_styles_and_drops_skips():
    replies = iter(['{"keyword": "k?", "paraphrase": "p?"}', '{"skip": true}'])

    def create(**kwargs):
        message = SimpleNamespace(content=next(replies))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    passages = [
        {"chunk_id": f"r{i}-0", "tmdb_id": i, "text": "Some text.", "title": "T", "year": 2000}
        for i in (1, 2)
    ]
    cases = rv.generate_questions(client, "m", passages)
    assert [c["id"] for c in cases] == ["r1-0:keyword", "r1-0:paraphrase"]


def test_reranked_method_is_scored_and_compared(con):
    from test_assistant_search import ReverseReranker

    cases = [case("r2-0", 1, "Interstellar", PASSAGES[1][2], "Hans Zimmer")]
    hits, _, seconds = rv.score(con, FakeEmbedder(), cases, reranker=ReverseReranker())
    assert len(seconds) == 2  # one per setting
    assert {h.method for h in hits} == set(rv.METHODS)
    report = rv.summarize(hits, cases, 0, "m", seconds)
    assert "Reranked vs hybrid" in report and "Reranking costs" in report

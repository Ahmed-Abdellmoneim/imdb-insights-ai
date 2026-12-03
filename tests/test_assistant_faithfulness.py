"""Faithfulness evaluation: judge parsing, metrics, the grading sample and agreement."""

from types import SimpleNamespace

import pytest

from imdb_insights.assistant import faithfulness as ft


def record(id_="f01", answer="Great score [R1].", labels=("R1", "R2")):
    return {
        "id": id_,
        "tmdb_id": 1,
        "question": "What do reviewers think of the music in Interstellar?",
        "model": "agent-model",
        "prompt_version": "abc",
        "answer": answer,
        "tools": ["search_reviews"],
        "sources": [
            {"label": label, "title": "T", "year": 2014, "rating": 9.0, "text": f"text {label}"}
            for label in labels
        ],
        "tokens": 10,
    }


def test_parse_claims_drops_invented_labels_and_empty_claims():
    raw = """Here you go: {"claims": [
        {"claim": "The score is loud.", "cited": ["[R1]"], "supported_by": ["R1", "R9"]},
        {"claim": "", "cited": [], "supported_by": []},
        {"claim": "Zimmer wrote it.", "cited": ["R9"], "supported_by": []}
    ]}"""
    claims = ft.parse_claims(raw, {"R1", "R2"})
    assert [c.claim for c in claims] == ["The score is loud.", "Zimmer wrote it."]
    assert claims[0].cited == ["R1"] and claims[0].supported_by == ["R1"]
    assert claims[1].cited == []  # R9 was never retrieved
    with pytest.raises(ValueError):
        ft.parse_claims("no json here", {"R1"})


def test_claim_verdicts():
    assert ft.Claim("a", ["R1"], ["R1"]).citation_ok is True
    assert ft.Claim("a", ["R1"], ["R2"]).citation_ok is False  # true, but wrong citation
    assert ft.Claim("a", ["R1"], ["R2"]).supported is True
    assert ft.Claim("a", [], []).citation_ok is None


def fake_client(reply):
    def create(**kwargs):
        create.kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), create


def test_judge_sends_passages_and_answer_and_records_failures():
    client, create = fake_client(
        '{"claims": [{"claim": "c", "cited": ["R1"], "supported_by": []}]}'
    )
    judged = ft.judge(client, "qwen/x", record())
    assert len(judged.claims) == 1 and not judged.error
    prompt = create.kwargs["messages"][0]["content"]
    assert "[R1] T (2014), 9/10: text R1" in prompt and "Great score [R1]." in prompt
    assert create.kwargs["reasoning_effort"] == "none"

    broken, _ = fake_client("sorry")
    assert "ValueError" in ft.judge(broken, "other", record()).error


def judged_set():
    return [
        ft.Judged(
            "f01",
            "q1",
            [ft.Claim("ok", ["R1"], ["R1"]), ft.Claim("wrong cite", ["R2"], ["R1"])],
        ),
        ft.Judged("f02", "q2", [ft.Claim("invented", ["R1"], []), ft.Claim("uncited", [], [])]),
    ]


def test_summarize_counts_claims():
    report = ft.summarize([record("f01"), record("f02", "No citations here.")], judged_set(), "j")
    assert "| claims checked | 4 |" in report
    assert "**50% (2/4)**" in report  # faithfulness: "ok" and "wrong cite"
    assert "**33% (1/3)**" in report  # citation accuracy over the three cited claims
    assert "| uncited claims | 25% (1/4) |" in report
    assert "| answers with citations | 50% (1/2) |" in report
    assert "Judge not yet validated" in report


def test_sample_keeps_every_rejection_and_the_sheet_shows_cited_passages():
    sample = ft.sample_claims(judged_set())
    assert len(sample) == 3  # uncited claims are not graded
    assert sum(not s["judge_ok"] for s in sample) == 2
    page = ft.sheet_html(sample, [record("f01"), record("f02")])
    assert page.count('class="item"') == 3 and "text R2" in page
    assert "<script>" in page and "Download grades" in page


def test_agreement_weights_strata_and_computes_kappa():
    judged = judged_set()
    sample = ft.sample_claims(judged)
    by_claim = {s["claim"]: s["id"] for s in sample}
    grades = {by_claim["ok"]: "yes", by_claim["wrong cite"]: "no", by_claim["invented"]: "yes"}
    text = ft.agreement(sample, grades, judged)
    assert "| supported | 1 | 100% (1/1) |" in text
    assert "| not supported | 2 | 50% (1/2) |" in text
    assert "**67%**" in text  # (1.0 * 1 + 0.5 * 2) / 3
    # grader says yes to 1/1 judge-yes and 1/2 judge-no: (1 * 1 + 0.5 * 2) / 3
    assert "corrected for the judge's errors: **67%** (the judge alone reported 33%)" in text
    assert ft.cohen_kappa([(True, True), (False, False)]) == 1.0
    assert ft.cohen_kappa([(True, False), (False, True)]) == -1.0


def test_make_questions_vary_aspect_and_form(tmp_path):
    import duckdb

    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    con.execute("create table movies (tmdb_id bigint, title varchar, year int)")
    con.execute("create table review_chunks (tmdb_id bigint)")
    for i in range(1, 6):
        con.execute("insert into movies values (?, ?, 2000)", [i, f"Film {i}"])
        con.execute(f"insert into review_chunks select {i} from range({ft.MIN_CHUNKS})")
    con.execute("insert into movies values (99, 'Few Reviews', 2000)")
    questions = ft.make_questions(con, 10, seed=3)
    assert len(questions) == 5 and all("Few Reviews" not in q["question"] for q in questions)
    assert len({q["question"].split(" in ")[0] for q in questions}) == 5
    assert questions == ft.make_questions(con, 10, seed=3)


def test_truncated_judge_reply_keeps_complete_claims():
    raw = '{"claims":[{"claim":"a","cited":["R1"],"supported_by":["R1"]},{"claim":"b","cit'
    assert [c.claim for c in ft.parse_claims(raw, {"R1"})] == ["a"]


def test_source_header_matches_what_the_agent_saw():
    assert ft.source_header({"label": "R2", "title": "T", "year": None, "rating": None}) == (
        "[R2] T, no rating"
    )
    assert ft.source_header({"label": "R3", "title": "T", "year": 1999, "rating": 7.5}) == (
        "[R3] T (1999), 7.5/10"
    )


def test_answers_that_gave_up_are_not_judged():
    records = [record("f01"), record("f02", ft.GAVE_UP + " within the allowed number of steps.")]
    judged = [
        ft.Judged("f01", "q1", [ft.Claim("ok", ["R1"], ["R1"])]),
        ft.Judged("f02", "q2", [ft.Claim("It failed.", [], [])]),
    ]
    report = ft.summarize(records, judged, "j")
    assert "| claims checked | 1 |" in report and "f02" not in report.split("| case |")[1]

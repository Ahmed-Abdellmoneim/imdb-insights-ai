"""``uv run python -m imdb_insights.assistant <command>``: ask, eval, traces and the
retrieval benchmark (retrieval-questions, retrieval-eval)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer

from ..config import get_settings
from ..ingest.pipeline import DB_FILENAME

app = typer.Typer(add_completion=False, help="The movie assistant (step 4).")


def llm_client():
    from openai import OpenAI

    settings = get_settings()
    if not settings.llm_api_key:
        typer.echo("Set LLM_API_KEY in .env (Groq's free tier works: console.groq.com).", err=True)
        raise typer.Exit(code=2)
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        max_retries=5,
        timeout=60,
    )


def build_embedder():
    from .embedder import Embedder

    return Embedder(get_settings().data_dir / "models" / "bge-small-en-v1.5")


def build_reranker():
    from .reranker import Reranker, default_model_dir

    return Reranker(default_model_dir(get_settings().data_dir))


def db_file() -> Path:
    return get_settings().data_dir / "processed" / DB_FILENAME


def build_agent(model: str | None = None):
    from .agent import Agent

    client = llm_client()
    db_path = db_file()
    agent = Agent(
        client,
        model or get_settings().llm_model,
        db_path,
        build_embedder(),
        reranker=build_reranker(),
    )
    return agent, db_path


def traces_path() -> Path:
    return get_settings().data_dir / "traces" / "assistant.jsonl"


@app.command()
def ask(question: Annotated[str, typer.Argument(help="A question about the movies.")]) -> None:
    """Answer one question in the terminal, with its sources and steps."""
    from . import tracing

    agent, _ = build_agent()
    answer = agent.ask(question)
    tracing.write_trace(
        traces_path(), tracing.trace_record(question, answer, model=agent.model, source="cli")
    )
    typer.echo(answer.text + "\n")
    for step in answer.steps:
        detail = step.error or f"{step.rows} rows"
        typer.echo(f"- {step.tool}({json.dumps(step.arguments)}) -> {detail}, {step.seconds}s")
    typer.echo(f"{answer.seconds}s, {answer.prompt_tokens + answer.completion_tokens} tokens")


@app.command("eval")
def evaluate(
    cases: Annotated[Path, typer.Option(help="Evaluation set.")] = Path("evals/assistant.json"),
    model: Annotated[str | None, typer.Option(help="Override LLM_MODEL.")] = None,
    repeat: Annotated[int, typer.Option(help="Run every case this many times.")] = 1,
) -> None:
    """Run the evaluation set and write reports/assistant_eval.md."""
    from . import evaluate as ev
    from . import tracing

    agent, db_path = build_agent(model)

    def record(question, answer):
        trace = tracing.trace_record(question, answer, model=agent.model, source="eval")
        tracing.write_trace(traces_path(), trace)

    from openai import RateLimitError

    results: list = []
    stopped = None
    try:
        for _ in range(repeat):
            ev.run(agent, ev.load_cases(cases), db_path, on_answer=record, into=results)
    except RateLimitError as exc:
        # Free tiers cap tokens per day; keep what already ran instead of losing it.
        stopped = f"Stopped early by the provider's rate limit: {str(exc)[:160]}"
    if not results:
        typer.echo(stopped or "No cases ran.", err=True)
        raise typer.Exit(code=1)
    report = ev.summarize(results, agent.model, repeats=repeat)
    if stopped:
        report += f"\n> {stopped}\n"
    out = Path("reports") / "assistant_eval.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")
    typer.echo(report)


@app.command()
def traces(
    write: Annotated[bool, typer.Option(help="Also write reports/assistant_traces.md.")] = False,
) -> None:
    """Latency, token, error and tool-use statistics from the recorded traces."""
    from . import tracing

    text = tracing.report(traces_path())
    if write:
        (Path("reports") / "assistant_traces.md").write_text(text, encoding="utf-8")
    typer.echo(text)


RETRIEVAL_CASES = Path("evals/retrieval.json")


@app.command("retrieval-questions")
def retrieval_questions(
    model: Annotated[str, typer.Option(help="Question writer (not the agent's model).")] = (
        "qwen/qwen3.8-27b"
    ),
    passages: Annotated[int, typer.Option(help="Passages to sample, one per movie.")] = 120,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 7,
    out: Annotated[Path, typer.Option(help="Where to write the questions.")] = RETRIEVAL_CASES,
) -> None:
    """Write the retrieval benchmark's questions (run once; the file is committed)."""
    from . import retrieval_eval as rv
    from . import search

    con = search.connect(db_file())
    try:
        sample = rv.sample_passages(con, passages, seed)
    finally:
        con.close()

    def progress(i, total, passage, questions):
        status = "skipped" if questions is None else "ok"
        typer.echo(f"{i}/{total} {passage['title'][:40]}: {status}")

    cases = rv.generate_questions(llm_client(), model, sample, on_progress=progress)
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps({"model": model, "seed": seed, "cases": cases}, indent=1, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    typer.echo(f"{len(cases)} questions from {len(sample)} passages -> {out}")


@app.command("retrieval-eval")
def retrieval_eval(
    cases: Annotated[Path, typer.Option(help="Benchmark questions.")] = RETRIEVAL_CASES,
) -> None:
    """Score each search method; write reports/retrieval_eval.md (no LLM calls)."""
    from . import retrieval_eval as rv
    from . import search

    data = json.loads(cases.read_text(encoding="utf-8"))
    con = search.connect(db_file())
    try:
        hits, stale, seconds = rv.score(
            con, build_embedder(), data["cases"], reranker=build_reranker()
        )
    finally:
        con.close()
    report = rv.summarize(hits, data["cases"], stale, data["model"], seconds)
    out = Path("reports") / "retrieval_eval.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")
    typer.echo(report)


FAITHFULNESS_QUESTIONS = Path("evals/faithfulness.json")


def faithfulness_dir() -> Path:
    """Answers, judgements and the grading sheet: they quote reviews, so not in git."""
    return get_settings().data_dir / "evals"


@app.command("faithfulness-eval")
def faithfulness_eval(
    judge_model: Annotated[str, typer.Option(help="Judge (not the agent's model).")] = (
        "qwen/qwen3.8-27b"
    ),
    questions: Annotated[int, typer.Option(help="Questions to create if none exist.")] = 30,
    seed: Annotated[int, typer.Option(help="Seed for creating the questions.")] = 11,
) -> None:
    """Answer the opinion questions, judge every claim, write the report and grading sheet.

    Answers already collected are kept, so a run stopped by a rate limit resumes.
    """
    from openai import RateLimitError

    from . import faithfulness as ft
    from . import search

    if not FAITHFULNESS_QUESTIONS.exists():
        con = search.connect(db_file())
        try:
            made = ft.make_questions(con, questions, seed)
        finally:
            con.close()
        FAITHFULNESS_QUESTIONS.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    cases = json.loads(FAITHFULNESS_QUESTIONS.read_text(encoding="utf-8"))

    folder = faithfulness_dir()
    folder.mkdir(parents=True, exist_ok=True)
    answers_path = folder / "faithfulness_answers.json"
    records = json.loads(answers_path.read_text(encoding="utf-8")) if answers_path.exists() else []
    done = {r["id"] for r in records}
    todo = [c for c in cases if c["id"] not in done]
    if todo:
        agent, _ = build_agent()
        try:
            for case in todo:
                records.append(ft.collect_answer(agent, case))
                answers_path.write_text(json.dumps(records, indent=1), encoding="utf-8")
                typer.echo(f"answered {case['id']}: {case['question']}")
        except RateLimitError as exc:
            typer.echo(f"Stopped by the rate limit; rerun later to resume. {str(exc)[:160]}")
            raise typer.Exit(code=3) from exc

    judged_path = folder / "faithfulness_judged.json"
    old = (
        {j.id: j for j in ft.judged_from_json(json.loads(judged_path.read_text("utf-8")))}
        if judged_path.exists()
        else {}
    )
    client = llm_client()
    judged = []
    for record in records:
        if record["answer"].startswith(ft.GAVE_UP):
            judged.append(ft.Judged(record["id"], record["question"]))
            continue
        previous = old.get(record["id"])
        if previous and not previous.error:
            judged.append(previous)
            continue
        for _ in range(20):
            try:
                judged.append(ft.judge(client, judge_model, record))
                break
            except RateLimitError:
                # Per-minute limits on free tiers: wait for the window to roll over.
                time.sleep(30)
        else:
            typer.echo("The judge stayed rate-limited; rerun later to resume.")
            raise typer.Exit(code=3)
        judged_path.write_text(json.dumps(ft.judged_to_json(judged), indent=1), "utf-8")
        typer.echo(f"judged {record['id']}: {len(judged[-1].claims)} claims")
    judged_path.write_text(json.dumps(ft.judged_to_json(judged), indent=1), "utf-8")

    sample = ft.sample_claims(judged)
    (folder / "faithfulness_sample.json").write_text(json.dumps(sample, indent=1), "utf-8")
    sheet = folder / "faithfulness_sheet.html"
    sheet.write_text(ft.sheet_html(sample, records), encoding="utf-8")
    report = ft.summarize(records, judged, judge_model)
    (Path("reports") / "faithfulness_eval.md").write_text(report, encoding="utf-8")
    typer.echo(report)
    typer.echo(f"Grading sheet: {sheet.resolve()}")


@app.command("faithfulness-agreement")
def faithfulness_agreement(
    grades: Annotated[Path, typer.Argument(help="faithfulness_grades.json from the sheet.")],
    judge_model: Annotated[str, typer.Option(help="The judge used.")] = "qwen/qwen3.8-27b",
    grader: Annotated[str, typer.Option(help="Who graded (shown in the report).")] = "a person",
) -> None:
    """Compare independent grades with the judge and add the result to the report."""
    from . import faithfulness as ft

    folder = faithfulness_dir()
    records = json.loads((folder / "faithfulness_answers.json").read_text("utf-8"))
    judged = ft.judged_from_json(
        json.loads((folder / "faithfulness_judged.json").read_text("utf-8"))
    )
    sample = json.loads((folder / "faithfulness_sample.json").read_text("utf-8"))
    text = ft.agreement(sample, json.loads(grades.read_text("utf-8")), judged, grader)
    report = ft.summarize(records, judged, judge_model, agreement=text)
    (Path("reports") / "faithfulness_eval.md").write_text(report, encoding="utf-8")
    typer.echo(report)

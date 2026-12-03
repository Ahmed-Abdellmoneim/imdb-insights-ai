"""Faithfulness of opinion answers: is every claim backed by the review passages?

The retrieval benchmark checks that search finds the right passages; this checks what the
model writes with them. It follows the RAGAS faithfulness metric (Es et al., 2023): an LLM
judge splits each answer into atomic claims and checks every claim against the retrieved
passages. The judge here also checks citations, since the app shows users the cited sources:

* faithfulness: share of claims that some retrieved passage supports (the RAGAS metric);
* citation accuracy: share of cited claims that one of their own cited passages supports;
* uncited claims: claims with no citation at all.

The judge (Qwen3 by default) is a different model family from the agent (GPT-OSS), so it
does not grade its own writing. A judge is only worth trusting once it agrees with a
person: ``sheet`` writes an HTML page for grading a stratified sample of claims by hand,
and ``agreement`` compares those grades with the judge's verdicts.

Answers and passages contain TMDB review text, so they stay in the git-ignored data folder;
only the questions and the aggregate report are committed.
"""

from __future__ import annotations

import html
import json
import random
import re
from dataclasses import asdict, dataclass, field

import duckdb

from .agent import PROMPT_VERSION, cited_labels

ASPECTS = [
    "the acting",
    "the music",
    "the pacing",
    "the ending",
    "the visual effects",
    "the script and dialogue",
    "the villain",
    "the cinematography",
    "the humour",
    "the length",
    "the lead performance",
    "the story",
]
TEMPLATES = [
    "What do reviewers think of {aspect} in {title}?",
    "How do reviewers rate {aspect} in {title} ({year})?",
    "Do reviewers like {aspect} in {title}?",
    "What are the main complaints about {aspect} in {title}?",
]
MIN_CHUNKS = 15
GAVE_UP = "I couldn't finish answering"  # the agent's reply when it hits MAX_STEPS
JUDGE_MAX_TOKENS = 900  # Groq's free tier allows Qwen3 1,000 output tokens a minute
SAMPLE_SIZE = 60  # claims graded independently of the judge
MAX_FLAGGED = 25  # of which at most this many are claims the judge rejected

JUDGE_PROMPT = """You check whether an answer about movie reviews is supported by the review
passages the answering system retrieved. Judge only against the passages, never your own
knowledge of the film.

Passages (each headed by its label, the film and the reviewer's own rating):
{passages}

Answer:
\"\"\"{answer}\"\"\"

Split the answer into its atomic claims (one fact or opinion each; skip headings, greetings
and offers of further help). For every claim give:
- "claim": the claim as one short sentence (at most 20 words);
- "cited": the passage labels the answer cites for it, e.g. ["R1"], or [] if none;
- "supported_by": the labels of the passages that state or clearly imply it, or [].

Rules: a summary ("most reviewers", "overall") is supported only if the passages together
show it. A claim that the reviews do not discuss something is supported if no passage
discusses it. Paraphrase is fine; added specifics (names, numbers, scenes, how many
reviewers) that no passage contains are not supported.

Answer with compact JSON only, no line breaks or indentation:
{{"claims":[{{"claim":"...","cited":[],"supported_by":[]}}]}}"""


# --- questions --------------------------------------------------------------------------


def make_questions(con: duckdb.DuckDBPyConnection, n: int, seed: int) -> list[dict]:
    """``n`` opinion questions about random well-reviewed movies, varied in aspect and form."""
    movies = con.execute(
        f"""
        select m.tmdb_id, m.title, m.year from movies m
        join (select tmdb_id from review_chunks group by tmdb_id
              having count(*) >= {MIN_CHUNKS}) using (tmdb_id)
        order by m.tmdb_id
        """
    ).fetchall()
    rng = random.Random(seed)
    questions = []
    for i, (tmdb_id, title, year) in enumerate(rng.sample(movies, min(n, len(movies)))):
        template = TEMPLATES[i % len(TEMPLATES)]
        aspect = ASPECTS[i % len(ASPECTS)]
        questions.append(
            {
                "id": f"f{i + 1:02d}",
                "tmdb_id": tmdb_id,
                "question": template.format(aspect=aspect, title=title, year=year),
            }
        )
    return questions


# --- answers ----------------------------------------------------------------------------


def collect_answer(agent, question: dict) -> dict:
    answer = agent.ask(question["question"])
    return {
        **question,
        "model": agent.model,
        "prompt_version": PROMPT_VERSION,
        "answer": answer.text,
        "tools": [s.tool for s in answer.steps],
        "sources": [
            {"label": s.label, "title": s.title, "year": s.year, "rating": s.rating, "text": s.text}
            for s in answer.sources
        ],
        "tokens": answer.prompt_tokens + answer.completion_tokens,
    }


# --- judging ----------------------------------------------------------------------------


@dataclass
class Claim:
    claim: str
    cited: list[str]
    supported_by: list[str]

    @property
    def supported(self) -> bool:
        return bool(self.supported_by)

    @property
    def citation_ok(self) -> bool | None:
        """Does one of its own cited passages support it? None if it cites nothing."""
        return bool(set(self.cited) & set(self.supported_by)) if self.cited else None


@dataclass
class Judged:
    id: str
    question: str
    claims: list[Claim] = field(default_factory=list)
    error: str = ""


def parse_claims(raw: str, labels: set[str]) -> list[Claim]:
    """The judge's JSON, keeping only labels that exist (a judge can invent them too)."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    try:
        items = json.loads(match.group(0)).get("claims", []) if match else None
    except json.JSONDecodeError:
        items = None
    if items is None:
        # A reply cut off by the token cap: keep the claims that were written in full.
        items = [json.loads(m) for m in re.findall(r'\{"claim"[^{}]*\}', raw or "")]
        if not items:
            raise ValueError("no JSON in the judge's reply")
    claims = []
    for item in items:
        if not isinstance(item, dict) or not str(item.get("claim", "")).strip():
            continue
        clean = [str(x).strip().strip("[]") for x in item.get("cited") or [] if isinstance(x, str)]
        support = [
            str(x).strip().strip("[]") for x in item.get("supported_by") or [] if isinstance(x, str)
        ]
        claims.append(
            Claim(
                str(item["claim"]).strip(),
                [x for x in clean if x in labels],
                [x for x in support if x in labels],
            )
        )
    return claims


def source_header(source: dict) -> str:
    """The passage heading as the agent saw it: label, film and the reviewer's rating."""
    rating = source.get("rating")
    rated = (
        f"{rating:g}/10" if isinstance(rating, int | float) and rating == rating else "no rating"
    )
    year = f" ({source['year']})" if source.get("year") else ""
    return f"[{source['label']}] {source['title']}{year}, {rated}"


def judge_prompt(record: dict) -> str:
    passages = "\n\n".join(f"{source_header(s)}: {s['text']}" for s in record["sources"])
    return JUDGE_PROMPT.format(passages=passages or "(none)", answer=record["answer"])


def judge(client, model: str, record: dict) -> Judged:
    result = Judged(record["id"], record["question"])
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": judge_prompt(record)}],
            temperature=0,
            max_tokens=JUDGE_MAX_TOKENS,
            **({"reasoning_effort": "none"} if "qwen" in model else {}),
        )
        labels = {s["label"] for s in record["sources"]}
        result.claims = parse_claims(response.choices[0].message.content, labels)
    except (ValueError, json.JSONDecodeError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    return result


# --- report -----------------------------------------------------------------------------


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "n/a"


def summarize(
    records: list[dict], judged: list[Judged], judge_model: str, agreement: str = ""
) -> str:
    gave_up = {r["id"] for r in records if r["answer"].startswith(GAVE_UP)}
    judged = [j for j in judged if j.id not in gave_up]  # nothing to check there
    claims = [c for j in judged for c in j.claims]
    cited = [c for c in claims if c.cited]
    answers_ok = [j for j in judged if j.claims and all(c.supported for c in j.claims)]
    per_answer = [sum(c.supported for c in j.claims) / len(j.claims) for j in judged if j.claims]
    searched = sum("search_reviews" in r["tools"] for r in records)
    with_citations = sum(bool(cited_labels(r["answer"])) for r in records)
    models = sorted({r["model"] for r in records})
    versions = sorted({r["prompt_version"] for r in records})
    lines = [
        "# Opinion answers: faithfulness",
        "",
        f"{len(records)} opinion questions about random movies (aspect and wording varied), "
        f"answered by `{', '.join(models)}` (prompt `{', '.join(versions)}`) and judged "
        f"claim by claim by `{judge_model}`, following the RAGAS faithfulness metric.",
        "",
        "| measure | result |",
        "|---|---|",
        f"| answers that searched the reviews | {_share(searched, len(records))} |",
        f"| answers with citations | {_share(with_citations, len(records))} |",
        f"| answers that ran out of steps (no claims to check) | "
        f"{_share(sum(r['answer'].startswith(GAVE_UP) for r in records), len(records))} |",
        f"| claims checked | {len(claims)} |",
        f"| **faithfulness** (claims supported by a retrieved passage) | "
        f"**{_share(sum(c.supported for c in claims), len(claims))}** |",
        "| mean faithfulness per answer | "
        + (f"{sum(per_answer) / len(per_answer):.0%}" if per_answer else "n/a")
        + " |",
        f"| answers with every claim supported | {_share(len(answers_ok), len(judged))} |",
        f"| **citation accuracy** (cited claims backed by their own citation) | "
        f"**{_share(sum(bool(c.citation_ok) for c in cited), len(cited))}** |",
        f"| uncited claims | {_share(len(claims) - len(cited), len(claims))} |",
    ]
    errors = [j for j in judged if j.error]
    if errors:
        lines.append(f"| judge failures (excluded) | {len(errors)} |")
    lines += [
        "",
        "Per answer (claims supported / claims, cited claims with a correct citation):",
        "",
    ]
    lines += ["| case | question | supported | citations correct |", "|---|---|---|---|"]
    for j in judged:
        own = [c for c in j.claims if c.cited]
        lines.append(
            f"| {j.id} | {j.question} | {sum(c.supported for c in j.claims)}/{len(j.claims)} "
            f"| {sum(bool(c.citation_ok) for c in own)}/{len(own)} |"
        )
    lines += [
        "",
        agreement
        or "Judge not yet validated: grade the sample in the sheet `faithfulness-eval` writes, "
        "then run `faithfulness-agreement`.",
        "",
    ]
    return "\n".join(lines)


# --- human validation -------------------------------------------------------------------


def sample_claims(judged: list[Judged], seed: int = 0) -> list[dict]:
    """Cited claims for hand grading: every rejected one (up to MAX_FLAGGED), rest random.

    Rejections are rare, so a uniform sample would hardly test whether the judge's "not
    supported" can be trusted. The report weights the strata back to the population.
    """
    pool = [
        {"id": f"{j.id}-{i}", "case": j.id, "claim": c.claim, "cited": c.cited, "judge": c}
        for j in judged
        for i, c in enumerate(j.claims)
        if c.cited
    ]
    rng = random.Random(seed)
    flagged = [p for p in pool if not p["judge"].citation_ok]
    passed = [p for p in pool if p["judge"].citation_ok]
    picked = rng.sample(flagged, min(MAX_FLAGGED, len(flagged)))
    picked += rng.sample(passed, min(SAMPLE_SIZE - len(picked), len(passed)))
    rng.shuffle(picked)
    return [
        {**{k: v for k, v in p.items() if k != "judge"}, "judge_ok": bool(p["judge"].citation_ok)}
        for p in picked
    ]


SHEET_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}
.item{border:1px solid #ccc;border-radius:8px;padding:1em;margin:1em 0}
.claim{font-size:1.1em;font-weight:600;margin:.3em 0 .8em}
.passage{background:#f6f6f6;border-left:3px solid #999;padding:.5em .8em;margin:.4em 0;
white-space:pre-wrap}
.choices button{margin-right:.5em;padding:.4em 1em;border-radius:6px;border:1px solid #888;
background:#fff;cursor:pointer}
.choices button.on{background:#2b6;color:#fff;border-color:#2b6}
.choices button.no.on{background:#c33;border-color:#c33}
.choices button.unsure.on{background:#888;border-color:#888}
#bar{position:sticky;top:0;background:#fff;padding:.6em 0;border-bottom:1px solid #ddd}
"""

SHEET_SCRIPT = """
const KEY = "faithfulness-grades";
const grades = JSON.parse(localStorage.getItem(KEY) || "{}");
function paint() {
  document.querySelectorAll(".item").forEach(item => {
    item.querySelectorAll("button").forEach(b =>
      b.classList.toggle("on", grades[item.dataset.id] === b.dataset.v));
  });
  document.getElementById("count").textContent =
    Object.keys(grades).length + " / " + document.querySelectorAll(".item").length + " graded";
}
document.addEventListener("click", e => {
  const b = e.target.closest(".choices button");
  if (!b) return;
  grades[b.closest(".item").dataset.id] = b.dataset.v;
  localStorage.setItem(KEY, JSON.stringify(grades));
  paint();
});
function download() {
  const blob = new Blob([JSON.stringify(grades, null, 1)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "faithfulness_grades.json";
  a.click();
}
paint();
"""


def sheet_html(sample: list[dict], records: list[dict]) -> str:
    texts = {
        (r["id"], s["label"]): f"{source_header(s)}: {s['text']}"
        for r in records
        for s in r["sources"]
    }
    items = []
    for n, item in enumerate(sample, start=1):
        passages = "".join(
            '<div class="passage">'
            f"{html.escape(texts.get((item['case'], label), f'[{label}] (missing)'))}</div>"
            for label in item["cited"]
        )
        items.append(
            f'<div class="item" data-id="{item["id"]}"><div>{n}.</div>'
            f'<div class="claim">{html.escape(item["claim"])}</div>{passages}'
            '<div class="choices">'
            '<button data-v="yes">Supported</button>'
            '<button class="no" data-v="no">Not supported</button>'
            '<button class="unsure" data-v="unsure">Unsure</button></div></div>'
        )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Grade claims</title><style>{SHEET_STYLE}</style></head><body>
<h1>Is each claim supported by its cited passage(s)?</h1>
<p>Read the claim and the passage(s) shown below it. <b>Supported</b>: the passage says it
or clearly implies it (paraphrase is fine). <b>Not supported</b>: it is missing, contradicted,
or adds details the passage does not contain (names, numbers, "most reviewers" from one
review). Judge from the passages only, not from what you know about the film. Choices are
saved in this browser; press <b>Download grades</b> at the end.</p>
<div id="bar"><span id="count"></span> &nbsp;
<button onclick="download()">Download grades</button></div>
{"".join(items)}
<p><button onclick="download()">Download grades</button></p>
<script>{SHEET_SCRIPT}</script></body></html>"""


def agreement(
    sample: list[dict], grades: dict, judged: list[Judged], grader: str = "a person"
) -> str:
    """Judge vs an independent grader (a person, or a stronger model when no one graded),
    with the strata weighted to all cited claims."""
    graded = [s for s in sample if grades.get(s["id"]) in ("yes", "no")]
    if not graded:
        return "No usable grades."
    unsure = sum(grades.get(s["id"]) == "unsure" for s in sample)
    cited = [c for j in judged for c in j.claims if c.cited]
    population = {
        True: sum(bool(c.citation_ok) for c in cited),
        False: sum(not c.citation_ok for c in cited),
    }
    lines = [
        f"## Judge vs {'human' if grader == 'a person' else grader}",
        "",
        f"{len(graded)} cited claims graded blind by {grader} "
        f"({unsure} marked unsure and left out), "
        "sampled with every claim the judge rejected (up to "
        f"{MAX_FLAGGED}) plus random accepted ones.",
        "",
        "| judge said | claims graded | grader agreed |",
        "|---|---|---|",
    ]
    rates = {}
    for verdict, label in ((True, "supported"), (False, "not supported")):
        group = [s for s in graded if s["judge_ok"] is verdict]
        agree = sum((grades[s["id"]] == "yes") is verdict for s in group)
        rates[verdict] = agree / len(group) if group else None
        lines.append(f"| {label} | {len(group)} | {_share(agree, len(group))} |")
    total = population[True] + population[False]
    if total and all(r is not None for r in rates.values()):
        weighted = (rates[True] * population[True] + rates[False] * population[False]) / total
        lines += [
            "",
            f"Estimated judge accuracy over all {total} cited claims (strata weighted by "
            f"how often the judge gives each verdict): **{weighted:.0%}**.",
        ]
        # Share of cited claims the grader would call supported: P(grader yes | judge said X)
        # weighted by how often the judge says X. Corrects the judge's bias either way.
        corrected = (
            rates[True] * population[True] + (1 - rates[False]) * population[False]
        ) / total
        lines.append(
            f"Citation accuracy corrected for the judge's errors: **{corrected:.0%}** "
            f"(the judge alone reported {population[True] / total:.0%})."
        )
    both = [(s["judge_ok"], grades[s["id"]] == "yes") for s in graded]
    lines.append(f"Cohen's kappa on the graded sample: {cohen_kappa(both):.2f}.")
    return "\n".join(lines)


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    a_yes = sum(a for a, _ in pairs) / n
    b_yes = sum(b for _, b in pairs) / n
    expected = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def judged_to_json(judged: list[Judged]) -> list[dict]:
    return [asdict(j) for j in judged]


def judged_from_json(items: list[dict]) -> list[Judged]:
    return [
        Judged(i["id"], i["question"], [Claim(**c) for c in i["claims"]], i.get("error", ""))
        for i in items
    ]

# Opinion answers: faithfulness

30 opinion questions about random movies (aspect and wording varied), answered by `openai/gpt-oss-120b` (prompt `045e4ffa08`) and judged claim by claim by `qwen/qwen3.8-27b`, following the RAGAS faithfulness metric.

| measure | result |
|---|---|
| answers that searched the reviews | 100% (30/30) |
| answers with citations | 80% (24/30) |
| answers that ran out of steps (no claims to check) | 7% (2/30) |
| claims checked | 349 |
| **faithfulness** (claims supported by a retrieved passage) | **93% (323/349)** |
| mean faithfulness per answer | 92% |
| answers with every claim supported | 64% (18/28) |
| **citation accuracy** (cited claims backed by their own citation) | **91% (229/253)** |
| uncited claims | 28% (96/349) |

Per answer (claims supported / claims, cited claims with a correct citation):

| case | question | supported | citations correct |
|---|---|---|---|
| f01 | What do reviewers think of the acting in Dune: Part Two? | 19/19 | 16/16 |
| f03 | Do reviewers like the pacing in Missing? | 18/18 | 11/11 |
| f04 | What are the main complaints about the ending in Project Hail Mary? | 16/17 | 11/11 |
| f05 | What do reviewers think of the visual effects in Air? | 6/8 | 1/3 |
| f06 | How do reviewers rate the script and dialogue in Argo (2012)? | 13/13 | 12/12 |
| f07 | Do reviewers like the villain in Midnight in Paris? | 6/6 | 0/0 |
| f08 | What are the main complaints about the cinematography in Perfect Days? | 7/8 | 3/4 |
| f09 | What do reviewers think of the humour in The Fabelmans? | 4/4 | 3/3 |
| f10 | How do reviewers rate the length in Drive (2011)? | 10/10 | 9/9 |
| f11 | Do reviewers like the lead performance in Mission: Impossible? | 9/10 | 5/6 |
| f12 | What are the main complaints about the story in The Creator? | 23/23 | 16/16 |
| f13 | What do reviewers think of the acting in The Irishman? | 14/14 | 8/10 |
| f14 | How do reviewers rate the music in Where Eagles Dare (1968)? | 7/7 | 5/5 |
| f15 | Do reviewers like the pacing in Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb? | 13/13 | 13/13 |
| f16 | What are the main complaints about the ending in Bring Her Back? | 5/5 | 2/2 |
| f17 | What do reviewers think of the visual effects in Eyes Wide Shut? | 16/16 | 10/11 |
| f18 | How do reviewers rate the script and dialogue in Everything Everywhere All at Once (2022)? | 28/28 | 28/28 |
| f19 | Do reviewers like the villain in The Proposition? | 6/7 | 5/5 |
| f21 | What do reviewers think of the humour in Backrooms? | 9/11 | 4/6 |
| f22 | How do reviewers rate the length in Full Metal Jacket (1987)? | 4/4 | 2/2 |
| f23 | Do reviewers like the lead performance in Jaws? | 18/18 | 13/13 |
| f24 | What are the main complaints about the story in High Noon? | 5/13 | 5/9 |
| f25 | What do reviewers think of the acting in Guardians of the Galaxy Vol. 2? | 11/17 | 6/13 |
| f26 | How do reviewers rate the music in High Fidelity (2000)? | 8/10 | 8/10 |
| f27 | Do reviewers like the pacing in Prey? | 11/11 | 5/5 |
| f28 | What are the main complaints about the ending in A Quiet Place? | 14/14 | 10/10 |
| f29 | What do reviewers think of the visual effects in FX's A Christmas Carol? | 13/13 | 13/13 |
| f30 | How do reviewers rate the script and dialogue in Avatar: Fire and Ash (2025)? | 10/12 | 5/7 |

## Judge vs Claude Opus 5.5 (a third model family, not a person)

60 cited claims graded blind by Claude Opus 5.5 (a third model family, not a person) (0 marked unsure and left out), sampled with every claim the judge rejected (up to 25) plus random accepted ones.

| judge said | claims graded | grader agreed |
|---|---|---|
| supported | 36 | 81% (29/36) |
| not supported | 24 | 96% (23/24) |

Estimated judge accuracy over all 253 cited claims (strata weighted by how often the judge gives each verdict): **82%**.
Citation accuracy corrected for the judge's errors: **73%** (the judge alone reported 91%).
Cohen's kappa on the graded sample: 0.73.

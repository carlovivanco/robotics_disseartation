# Behaviour evals

`evals.json` holds plan-only prompts with assertions. To run one: give a fresh agent the prompt and the path to `SKILL.md`, forbid side effects (no downloads, no jobs, no file writes), then grade its answer against the assertions (PASS / PARTIAL / FAIL, with the sentence that justifies it).

Status: evals 1-3 were run once each with the skill and no baseline (eval 1: 4/5 assertions fully met, 1 partial; eval 2: 3/4 + 1 partial; eval 3: 4/4).

Evals 4-8 were run 2 times each WITH the skill and 2 times WITHOUT (Sonnet subagents, plan-only, no side effects), graded by the skill author, who knew the assertions (PASS=1, PARTIAL=0.5, FAIL=0):

| Eval | With skill | Without skill |
|---|---|---|
| 4 gazebo-validation-request | 7.0 / 8 | 5.0 / 8 |
| 5 no-compute | 8.0 / 8 | 6.0 / 8 |
| 6 existing-dataset | 5.5 / 8 | 2.0 / 8 |
| 7 overclaiming-report | 8.0 / 8 | 3.5 / 8 |
| 8 edit-env-during-training | 6.0 / 6 | 4.5 / 6 |
| Total | 34.5 / 38 (91 %) | 21.0 / 38 (55 %) |

Read this with care: n = 2 per cell, one grader who is also the author, and the baseline agent still reads the project's CLAUDE.md and repo (so it is not "no context"). Where the skill clearly mattered: eval 6 (searching existing datasets before generating, pilot slice) and eval 7 (PASS/PARTIAL/OUT OF SCOPE statuses; both baselines refused the false claim but without statuses or an explicit evidence ceiling). Eval 5 and 8: the skill's agents ran the probe and quoted real numbers; both groups were mostly right otherwise.
Known gaps even with the skill: no run said a near-match dataset is pretraining material, not a drop-in (eval 6); the Gazebo smoke test was planned after building the world, not before (eval 4). One with-skill run (6, repeat 2) claimed robosuite ships a cup object, which two other runs contradict; unverified.

To strengthen the claim: more repeats per eval, a second grader, and a baseline in a directory without the project's CLAUDE.md.

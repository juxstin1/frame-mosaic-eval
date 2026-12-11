# Frame Mosaic handoff

Updated after the November 24 evening session (merge recorded November 25 UTC).

## Current state

- Public repository: https://github.com/juxstin1/frame-mosaic-eval
- PR #1 is MERGED: https://github.com/juxstin1/frame-mosaic-eval/pull/1
- Verified merge time: 2026-11-25T03:29:56Z.
- Merge commit: 3fa3802bc94978da327c9012ad44832e0015471a.
- Local checkout remains on research/matched768-formats at c8b49b0.
- Do not assume local master has been updated. Inspect status before changing branches.
- PR contains 168 changed files: saved runs, runner/config, index, summaries, token audit,
  results page, charts, provenance notes and tests.
- No new inference calls were made during PR preparation or the subsequent analysis.
- User wants a deeper analysis next session, not an automatic new sweep.
- This handoff and the work below were left out of PR #1 and committed on 2026-12-10
  in a follow-up PR (branch research/matched768-followups).

## Boundaries

- Work in frame-mosaic-public. Leave the original Vision_Paper repository untouched.
- Preserve raw results, protocol files, archived source/config snapshots and hashes.
- Scripts for model sweeps are frozen; use runner/matched_768.py and existing flags/config.
  Do not invent inline inference scripts or install the dormant migration.
- Keep task artifacts in the public repo; never use AppData or temporary folders for drafts.
- Use python -B to avoid compiled caches containing private source paths.
- Do not start models, merge, or push additional work merely because this handoff lists next steps.
- Other work exists in the checkout. Do not overwrite, delete, or casually include it.

Work left out of PR #1 (committed later in the follow-up PR):
- analysis/make_results_html.py
- docs/results.html
- proposals/models.toml, proposals/opus_thinking.patch
- proposals/matched768_config/matched768_config.py (was runner/matched768_config.py)
- proposals/matched768_config/config_tests.py (was tests/test_matched768_config.py)

The first two appeared during PR preparation and belong to concurrent work.
The migration candidate and its tests are not the installed runner. Do not treat them as
evidence of live compatibility. Its tests need runner.matched_768.load_config, which the
installed runner does not have, so they are renamed to stay out of default pytest collection.

## Authoritative sources and reproduction

- analysis/run_index.json: select only table_cells.selected_path for the two cap-32 tables.
- analysis/results_page.py: committed offline page/chart/token generator.
- analysis/matched768_results.md: current comprehensive readable summary.
- analysis/matched768_tokens.json: per-format totals, medians, ranges, field coverage and notes.
- docs/matched768_results.html: committed HTML page.
- figures/matched768_formats.png: integer versus wrapper counts.
- figures/matched768_format_delta.png: changes in counts.
- figures/matched768_wrapper_tasks.png: task/label breakdown.
- analysis/matched768.py/.md and analysis/wrapper768.py/.md: older narrower summaries.
- analysis/thinking768.py: separate thinking round, not the main cap-32 tables.

Offline regeneration:
    python -B -m analysis.results_page

This writes outputs and may recreate a Matplotlib font cache under build/matplotlib.
That cache previously contained a private user font path. Inspect/audit afterward; do not
assume gitignored files meet the user's whole-folder privacy rule.

The main generator validates 35 selected complete runs / 5,250 responses:
result hashes; archived runner/config hashes; case coverage; model identity; cap; temperature;
saved options; matched images/questions/system prompts/truth; response format; raw response
and finish fields; independent reconstruction of exact-answer scores.

Passed checks before PR:
    python -B -m pytest -p no:cacheprovider tests/test_gen.py tests/test_mosaic.py tests/test_score.py tests/test_results_page.py -q
146 tests passed. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 was set.
All 163 pre-existing result files retained their hashes.
141 staged result/server artifacts matched the working bytes exactly.
.gitattributes prevents newline conversion in archived matched-768 and raw-tag-test files.

## What was tested

Each call receives one synthetic mosaic, not a playing video.
Source mosaics are resized to 768 x 768 with Pillow LANCZOS.
Main sweep: 3 tasks x 5 sizes (4, 9, 16, 36, 64) x 2 label settings x 5 sequences = 150 calls.
There are 75 scene-sequence groups, each tested with and without frame-number labels.
All models get matching image hashes for each condition.

Every prompt describes grid dimensions, row-major reading order and frame numbering.
With labels on, it explicitly says each frame has its number in the top-left corner.

Exact task questions:
- moving_dot: "A dot moves across the frames. At some frame it changes colour from blue to red and stays red. What is the number of the first frame in which the dot is red? Answer with the frame number only."
- tile_probe: "Exactly one frame contains a red star. What is the number of that frame? Answer with the frame number only."
- count_events: "In how many frames does a yellow star appear? Answer with the number only."

System instruction: "Respond with a single integer only. Do not explain or show working."

Important: the wrapper condition keeps that prose unchanged and changes the API response schema
from an integer to exactly {"answer": integer}. It is not a separately rewritten JSON prompt.
The prose/schema tension is a limitation and a useful future control, not something to hide or
retroactively fix in existing records.

Cap 32 for main tables. Non-Claude temperature is 0; Claude omits temperature.
Reasoning controls differ by model; Opus uses low effort and cannot be described as thinking-off.
Count exact valid completed answers as correct; invalid output and cutoffs remain wrong /150.
Same pixel dimensions do not establish equal image-token budgets or native preprocessing.

## Main scores

All entries below are correct /150; integer then wrapper.

| Model | Integer | Wrapper |
| --- | ---: | ---: |
| Gemma 4 12B local | 91 | 99 |
| Mistral Small 3.2 | 88 | 21 |
| Scout | 63 | incomplete |
| Qwen3-VL-30B | 90 | 50 |
| Gemma 4 26B | 58 | 104 |
| Nemotron 3.5 VL | 93 | 103 |
| Qwen3.8 | 117 | 118 |
| GLM-5.3-Flash | 123 | 118 |
| Haiku 5.5 | 3 | 124 |
| Sonnet 5.5 | 0 | 135 |
| Opus 5.5 | 131 | 147 |
| Kimi K3.1 Pro | 0 | 137 |
| Qwen4-Max | 124 | 138 |
| DeepSeek V4.1 Flash | 113 | 119 |
| MiMo V2.6 Pro | 119 | 109 |
| Inkling 2 Mini | 107 | 108 |
| Hy4 | 113 | 119 |
| Qwen3.5-397B | 128 | 130 |
| Gemini 3.7 Flash | incomplete | incomplete |

Opus wrapper 148/150 belongs to the older cap-4096 run and is not the main wrapper score.
New3 and new6 attempts remain separate. Qwen4-Max wrapper and both DeepSeek/MiMo formats
use completed new3 runs; the corresponding new6 attempts failed. Selection is the earliest
verified complete run, not the highest score. Never concatenate partial retries.

## Token interpretation

Missing reasoning_content is not evidence of zero reasoning.
Missing reasoning_tokens is not zero.
The user's publication screen marks a row "thinking unconfirmed" if median completion tokens
exceeds 9 or any positive reasoning usage is reported. The page additionally flags missing
reasoning counters and returned reasoning text. Length alone is not proof of hidden thought.

Qwen4-Max:
- integer: 124 correct, 10 cutoffs; completion median 2, range 2-32, total 649.
- wrapper: 138 correct, 0 cutoffs; median 6, range 6-8, total 966.
- reasoning counter absent on all 300 responses; both rows flagged.
- Nine of ten integer cutoffs contain only digits.

Kimi:
- integer: 0 correct, 150 cutoffs; every response 32 completion tokens, total 4,800.
- wrapper: 137 correct, 0 cutoffs; median 6, range 6-7, total 902.
- explicit zero reasoning tokens on all 300 responses.
- All integer cutoffs contain only digits, with repeated digits in inspected examples.
- Integer flagged by length rule; wrapper labeled provider-reported zero reasoning tokens.

Gemini:
- Integer failed attempt: 60 responses, 1,702 completion tokens, 1,659 reasoning tokens.
- Object failed attempt: 15 responses, 429 completion, 421 reasoning tokens.
- Object retry: 2 responses, 56 completion, 53 reasoning (26 and 27).
- No reasoning_content, but positive reasoning usage on every returned response.
- The old "ReportedReasoningTokens: 2" referred to a response count, not two tokens.
- These attempts overlap benchmark cases; never pool as independent extra observations.

## Newly computed paired findings (not yet added as a reproducible paired-analysis artifact)

These counts were computed read-only from selected, hash-verified saved logs after PR publication.
Preserve them as leads, then reproduce them in the offline analysis module before publication.

Format failures:
- Kimi: all 137 wrapper-correct cases were invalid in the integer run.
- Haiku: all 121 newly correct cases were invalid in the integer run.
- Sonnet: 134 newly correct cases came from invalid integer outputs; 1 from a valid wrong answer.
- Mistral: wrapper lost 68 previously correct answers to invalid output.
  Among 36 cases valid in both formats, wrapper gained 3 correct and lost 2.
- Qwen3-VL-30B: wrapper lost 41 previously correct answers to invalid output.
  Among 85 valid-in-both cases, gained 6 and lost 5.
- Gemma 26B: 35 newly correct cases were rescued from invalid integer answers;
  valid-in-both cases gained 13 and lost 2.
- Qwen4-Max: 9 newly correct cases were rescued from invalid integer answers;
  valid-in-both cases gained 8 and lost 3.
- GLM-Flash: 4 newly correct cases rescued from invalid outputs, 9 previously correct
  cases lost to invalid outputs; valid-in-both gained 1 and lost 1.

All 150 outputs valid in both formats:
- Gemma 12B: gained 16 correct, lost 8 (net +8).
- Nemotron: gained 10, lost 0 (net +10).
- MiMo: gained 2, lost 12 (net -10).
- Qwen3.5: gained 7, lost 5 (net +2).
- Qwen3.8: gained 8, lost 7 (net +1).
- DeepSeek: gained 15, lost 9 (net +6).
- Inkling: gained 9, lost 8 (net +1).
- Hy4: gained 12, lost 6 (net +6).

Do not use valid-only subsets as replacement leaderboard denominators. They are diagnostic,
post-outcome subsets. Keep all 150 calls in each headline score.

Frame labels, wrapper format:
| Model | Off /75 | On /75 | Paired gains | Paired losses |
| --- | ---: | ---: | ---: | ---: |
| Gemma 12B | 35 | 64 | 29 | 0 |
| Nemotron | 44 | 59 | 22 | 7 |
| MiMo | 45 | 64 | 22 | 3 |
| Qwen3.5 | 60 | 70 | 15 | 5 |
| Qwen4-Max | 68 | 70 | 6 | 4 |
| Kimi | 69 | 68 | 4 | 5 |
| Sonnet | 69 | 66 | 3 | 6 |
| Opus | 72 | 75 | 3 | 0 |

64 frames, no labels, wrapper:
| Model | moving_dot /5 | tile_probe /5 | count_events /5 |
| --- | ---: | ---: | ---: |
| Gemma 12B | 0 | 3 | 0 |
| Qwen4-Max | 5 | 4 | 5 |
| Kimi | 5 | 5 | 4 |
| Sonnet | 5 | 4 | 3 |
| Opus | 5 | 5 | 3 |
| Qwen3.5 | 3 | 2 | 5 |

The old N=12 breaking point is specific to the original tested setup, not a universal mosaic limit.
Five sequences per cell cannot establish a reliable 90% capacity boundary for the new models.

Wrapper ranking comparisons:
- Qwen4-Max versus Kimi: Qwen alone correct 9; Kimi alone correct 8; both wrong 4.
- Opus versus Qwen4-Max: Opus alone correct 12; Qwen alone correct 3; both wrong 0.
- Kimi versus Sonnet: Kimi alone correct 7; Sonnet alone correct 5; both wrong 8.
- These are descriptive paired counts, not proof of general superiority or an executable ensemble.

Separate completed thinking runs, hashes verified:
- GLM-Flash integer 123 -> 140: gained 20, lost 3; 16 newly correct cases rescued from invalid
  outputs; among valid-in-both cases gained 4 and lost 3. Thinking run cutoffs 0.
- Nemotron integer 93 -> 138: gained 48, lost 3; baseline had no invalid answers.
  Valid-in-both gained 48 and lost 2; one prior correct answer became invalid. Thinking cutoffs 2.
- Both saved request caps are 4096 and effort high.
- Prompt, cap and effort changed together. Attribute improvement to the configuration, not
  isolated thinking. Provider catalog max_tokens values are not the sent request caps.
- Other thinking runs are outside this checked comparison; inspect fresh status before claims.

## Provenance and privacy

- Gemma 91/150 requires runner_source.py AND launch_source.py in
  results/gemma_matched768_schema_v1/. The launcher overrides settings.
- Runner hash is historical; launcher hash was recorded later at indexing.
- Original bare-run server command was not saved; settings and binary/model hashes remain.
- Two server artifacts were redacted after the wrapper run:
  logs/server/gemma_object_20261124-223126.json
  logs/server/gemma_object_20261124-223126.log.err
- analysis/run_index.json artifact_redactions records scope/current hashes.
  Pre-redaction hashes were not recorded. Model/binary hash values and results were unchanged.
- Index publication audit corrected integer cutoff counts:
  Gemma 26B 0 -> 52; GLM-Flash 0 -> 21. Saved finish_reason fields support those corrections.
- Before push, two generated caches contained a private Windows username. At the user's
  instruction both were deleted, confirmed unstaged, and the audit was rerun.
- __pycache__/ and build/ were already gitignored. Ignoring does not satisfy a whole-folder scan.
- Final pre-push scan: 626 files; no file hits; no decompressed Git object hits.
- Commit author uses the GitHub noreply identity.
- Never include personal names, work-domain strings, private usernames or keys in public artifacts.

## Tomorrow: bounded deep dive

Owner: the assistant working with the user in the public repository.
Input: the frozen indexed runs, archived protocols, existing generator and the paired leads above.
No new model calls are needed for this first pass. No analytical blocker is known.

1. Inspect branch/status and preserve concurrent untracked files. Fetch remote state when needed;
   do not overwrite the checkout just to synchronize with the merged branch.
2. Extend the offline analysis (not the frozen sweep runner) to persist:
   - per-model paired format transition counts, including invalid-output transitions;
   - label gains/losses and task-by-grid-size breakdowns;
   - transparent token usage coverage and existing format/reasoning warnings;
   - the two verified completed thinking comparisons, kept separate.
3. Add uncertainty estimates appropriate to paired/reused cases. Labels share scene sequences
   and all models share cases; do not treat 5,250 calls as independent scenes. Document the
   estimand, resampling unit, stratification and multiple-comparison choices before conclusions.
4. Inspect a small reproducible set of error examples: repeated digits, whitespace-only output,
   valid wrong frame indices and event-count misses. Preserve original responses.
5. Write a short findings narrative distinguishing observed counts from causal hypotheses.
   Potential follow-up controls: repeated runs, more sequences, a schema-consistent JSON prompt,
   and a prose-only answer-format control. These require a separate experimental plan.

Acceptance:
- Main score totals remain exactly unchanged.
- Paired deltas reconcile to those score differences.
- Invalid/cutoff outcomes stay in denominators; no retry pooling.
- Token counters distinguish explicit zero from missing.
- Statistical assumptions and small-cell limits are visible.
- An offline command regenerates every published derived number.
- Raw result/snapshot hashes remain unchanged.
- Privacy audit is clean before any future commit/push.

First action next session: read this handoff and git status, then inspect analysis/results_page.py
and analysis/run_index.json. The user has not authorized launching the proposed follow-up experiments.

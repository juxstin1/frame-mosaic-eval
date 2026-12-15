# Supplementary Material

### Presentation Sensitivity in Vision–Language Evaluation

<p class="byline">Companion to the working manuscript · 14 December 2026</p>

## A. Saved model configurations

These identifiers and options are read from saved response records, not a current provider catalogue. “None” in the temperature column means the field was omitted. Empty options do not imply identical provider defaults. The original format study includes 18 models; the round-2 panel includes nine. Qwen4-Max did not complete layout or follow-up. Haiku was outside both follow-up plans; no further omission rationale is recorded.

<div class="config-table" markdown="1">

| Model | Saved identifier | Additional options | Temp. | Round 2 |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | `gemma4-12b-qat-q4_0-matched768` | `{}` | 0 | No |
| Mistral Small 3.2 | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | `{}` | 0 | No |
| Llama 4 Scout | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | `{}` | 0 | No |
| Qwen3-VL-30B | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `{}` | 0 | No |
| Gemma 4 26B | `google/gemma-4-26B-A4B-it` | `{"reasoning_effort":"none"}` | 0 | No |
| Nemotron 3.5 VL | `nvidia/NVIDIA-Nemotron-3.5-Super-VL` | `{"reasoning_effort":"none"}` | 0 | Yes |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B` | `{"reasoning_effort":"none"}` | 0 | No |
| GLM-5.3-Flash | `zai-org/GLM-5.3-Flash` | `{"reasoning_effort":"none"}` | 0 | No |
| Haiku 5.5 | `claude-haiku-5-5` | `{"thinking":{"type":"disabled"}}` | None | Yes |
| Sonnet 5.5 | `claude-sonnet-5-5` | `{"thinking":{"type":"between_tools"}}` | None | Yes |
| Opus 5.5 | `claude-opus-5-5` | `{"output_config":{"effort":"low"}}` | None | Yes |
| Kimi K3.1 Pro | `moonshotai/Kimi-K3.1-Pro` | `{"reasoning_effort":"none"}` | 0 | Yes |
| Qwen4-Max | `Qwen/Qwen4-Max` | `{"reasoning_effort":"none"}` | 0 | Yes |
| DeepSeek V4.1 Flash | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `{"reasoning_effort":"none"}` | 0 | No |
| MiMo V2.6 Pro | `XiaomiMiMo/MiMo-V2.6-Pro` | `{"reasoning_effort":"none"}` | 0 | No |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | `{"reasoning_effort":"none"}` | 0 | Yes |
| Hy4 | `tencent/Hy4` | `{"reasoning_effort":"none"}` | 0 | Yes |
| Qwen3.5-397B | `Qwen/Qwen3.5-397B-A17B` | `{"reasoning_effort":"none"}` | 0 | Yes |

</div>

The local Gemma identifier refers to the saved local deployment. The archived launcher is required to reconstruct its bare-integer configuration. Hosted model identities do not attest to unchanged weights, identical image preprocessing, or provider enforcement of every requested option. No inference about those hidden properties is used in the paper.

<!-- pagebreak -->

## B. Original matched-768 format results

<div class="format-tables" markdown="1">

| Model | Integer | Object | Integer cap | Object cap | Valid gains / losses |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 91 | 99 | 0 | 0 | 16 / 8 |
| Mistral Small 3.2 | 88 | 21 | 0 | 114 | 3 / 2 |
| Llama 4 Scout | 63 | — | 0 | — | — |
| Qwen3-VL-30B | 90 | 50 | 0 | 65 | 6 / 5 |
| Gemma 4 26B | 58 | 104 | 52 | 0 | 13 / 2 |
| Nemotron 3.5 VL | 93 | 103 | 0 | 0 | 10 / 0 |
| Qwen3.8-27B | 117 | 118 | 0 | 0 | 8 / 7 |
| GLM-5.3-Flash | 123 | 118 | 21 | 26 | 1 / 1 |
| Haiku 5.5 | 3 | 124 | 147 | 0 | 0 / 0 |
| Sonnet 5.5 | 0 | 135 | 146 | 0 | 1 / 0 |
| Opus 5.5 | 131 | 147 | 13 | 1 | 5 / 0 |
| Kimi K3.1 Pro | 0 | 137 | 150 | 0 | 0 / 0 |
| Qwen4-Max | 124 | 138 | 10 | 0 | 8 / 3 |
| DeepSeek V4.1 Flash | 113 | 119 | 0 | 0 | 15 / 9 |
| MiMo V2.6 Pro | 119 | 109 | 0 | 0 | 2 / 12 |
| Inkling 2 Mini | 107 | 108 | 0 | 0 | 9 / 8 |
| Hy4 | 113 | 119 | 0 | 0 | 12 / 6 |
| Qwen3.5-397B | 128 | 130 | 0 | 0 | 7 / 5 |

<p class="caption">Table S1. All selected original models, correct out of 150 per format. “Cap” is the number of output-cap terminations and is a subset of wrong answers. A dash denotes no selected complete run. Valid gains/losses refer only to the 17 paired models and are diagnostic; their denominator does not replace 150.</p>

Selected `table_cells` in `analysis/run_index.json` identify whole runs, never combined retries. Each run has 75 scene groups, each shown with and without labels; bootstrap sampling retains these groups. Both formats retain the integer-only system instruction.

For every paired model, the exact reconciliation is: **score change = rescued invalid answers − new invalid answers + valid gains − valid losses**. For Kimi this is 137 − 0 + 0 − 0 = 137. For Mistral it is 0 − 68 + 3 − 2 = −67. The verification checks this identity across all 17 pairs.

Here, “invalid” combines non-decodable output and cutoffs for transition accounting; exported baseline states keep them separate. A collapsed bootstrap interval at zero successes does not establish population impossibility.

| Model / format | Cutoffs | 32 tokens | Digits only | Zero reasoning / missing |
| --- | --- | --- | --- | --- |
| Kimi K3.1 Pro / integer | 150 | 150 | 150 | 150 / 0 |
| Haiku 5.5 / integer | 147 | 147 | 147 | 147 / 0 |
| Sonnet 5.5 / integer | 146 | 146 | 145 | 146 / 0 |
| Mistral Small 3.2 / object | 114 | 114 | 0 | 0 / 114 |
| Qwen3-VL-30B / object | 65 | 65 | 0 | 0 / 65 |

<p class="caption">Table S1b. Usage and output checks within selected cap terminations. “Zero reasoning / missing” counts provider-reported zero reasoning or thinking tokens versus absent counters. Digit strings and reported zeros do not establish a hidden computational mechanism. All listed cutoffs have nonempty output.</p>

</div>

<!-- pagebreak -->

## C. Layout and repeat results

| Model | Neither | Borders | Labels | Both | Right-edge: borders off → on |
| --- | --- | --- | --- | --- | --- |
| Opus 5.5 | 147 | 149 | 150 | 150 | 24 → 24 |
| Sonnet 5.5 | 119 | 134 | 133 | 139 | 20 → 24 |
| Haiku 5.5 | 90 | 105 | 128 | 144 | 17 → 24 |
| Kimi K3.1 Pro | 127 | 141 | 134 | 143 | 18 → 24 |
| Qwen3.5-397B | 116 | 126 | 139 | 142 | 20 → 24 |
| Hy4 | 114 | 128 | 128 | 128 | 19 → 23 |
| Nemotron 3.5 VL | 89 | 88 | 111 | 129 | 13 → 24 |
| Inkling 2 Mini | 69 | 72 | 117 | 124 | 16 → 23 |

<p class="caption">Table S2. Layout accuracy, out of 150 per setting. The right-edge comparison is borders off → on, with frame labels present, out of 24. Every row contains 600 calls on fresh scenes.</p>

| Model | Original | Repeat | Answers changed | Gained / lost |
| --- | --- | --- | --- | --- |
| Opus 5.5 | 147 | 148 | 1 | 1 / 0 |
| Sonnet 5.5 | 135 | 137 | 4 | 3 / 1 |
| Haiku 5.5 | 124 | 117 | 23 | 4 / 11 |
| Kimi K3.1 Pro | 137 | 136 | 1 | 0 / 1 |
| Qwen4-Max | 138 | 140 | 6 | 4 / 2 |
| Qwen3.5-397B | 130 | 130 | 5 | 1 / 1 |
| Hy4 | 119 | 125 | 17 | 9 / 3 |
| Nemotron 3.5 VL | 103 | 103 | 25 | 7 / 7 |
| Inkling 2 Mini | 108 | 105 | 23 | 3 / 6 |

<p class="caption">Table S3. One repeat of the original 150 object-format cases. Changed decoded answers include transitions to or from no valid answer, but two invalid answers both decode to no answer. Gained and lost count correctness changes only. All nine score-change p-values equal 1.0 after Holm adjustment.</p>

The repeat matches saved image hashes, prompts, system instructions, conditions, truth, model identifiers, request options, and temperatures. It does not control hidden provider revisions or establish a stable error probability for each case. Full task-by-grid-size counts are in the [evidence explorer](../evidence.html#layout) and `../data.json` under `layout.task_size`.

<!-- pagebreak -->

## D. Colour-probe profiles and selection

| Model | Codes | Fill | Mislabel | Ball | White | Total | Lure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Opus 5.5 | 67 | 67 | 44 | 60 | 57 | 295 | 39 |
| Sonnet 5.5 | 67 | 66 | 34 | 57 | 57 | 281 | 56 |
| Haiku 5.5 | 36 | 62 | 3 | 41 | 54 | 196 | 85 |
| Kimi K3.1 Pro | 42 | 49 | 12 | 42 | 41 | 186 | 78 |
| Qwen4-Max | 30 | 39 | 8 | 41 | 50 | 168 | 81 |
| Qwen3.5-397B | 23 | 46 | 1 | 26 | 36 | 132 | 89 |
| Hy4 | 23 | 32 | 2 | 28 | 30 | 115 | 86 |
| Nemotron 3.5 VL | 13 | 42 | 0 | 25 | 39 | 119 | 90 |
| Inkling 2 Mini | 23 | 43 | 12 | 38 | 41 | 157 | 73 |

<p class="caption">Table S4. Hard discovery probes. Similar-code reading, fill matching, misleading-label fill matching, and ball localization each have 90 calls; white detection has 72. “Lure” counts selections of the misleading target-code box among 90 labelled scenes. Nominal chance for each nine-box question is 1/9.</p>

<figure class="hard-figure"><img src="../figures/09_hard_label_transitions.svg" alt="Figure S1. Exploratory hard-set transitions, 18 paired scenes per gap. The line counts correct no-label answers. Bars partition labelled lure choices by whether the same scene was answered correctly without labels. Lure choices after a plain failure are compatible with fallback, but do not establish a fallback mechanism."><figcaption>Figure S1. Exploratory hard-set transitions, 18 paired scenes per gap. The line counts correct no-label answers. Bars partition labelled lure choices by whether the same scene was answered correctly without labels. Lure choices after a plain failure are compatible with fallback, but do not establish a fallback mechanism.</figcaption></figure>

The hard set followed an easier four-box study and a pilot that selected the ladder endpoints. Every hard cell contains 18 pairs. Haiku falls from 62/90 plain successes to 3/90 with labels, with 85 lure choices; 58 follow a correct plain answer. Opus's 39 lure choices include 17 after correct plain answers and 22 after noncorrect answers. Its concentration of lure choices at difficult gaps is compatible with increased reliance on text, but not exclusively fallback after plain failure. All model–gap transitions are exported in `../label_transitions.csv` and `hard.label_transitions` in the JSON.

Easy-probe totals out of 360 are Opus 5.5 360; Sonnet 5.5 360; Haiku 5.5 352; Kimi K3.1 Pro 353; Qwen4-Max 355; Qwen3.5-397B 332; Hy4 326; Nemotron 3.5 VL 332; Inkling 2 Mini 344. Opus and Sonnet both reach the ceiling. Moving from that set to the hard set changes box count, target colours, decoy similarity, and task content together, so the score difference does not isolate any single difficulty manipulation.

<!-- pagebreak -->

## E. Follow-up details and a traceable example

| Model | Gap 6 | Gap 4 | Gap 3 | All /216 | Lure /216 | No label /72 |
| --- | --- | --- | --- | --- | --- | --- |
| Opus 5.5 | 68 | 62 | 46 | 176 | 15 | 72 |
| Sonnet 5.5 | 56 | 27 | 10 | 93 | 120 | 70 |
| Kimi K3.1 Pro | 2 | 0 | 0 | 2 | 214 | 47 |
| Qwen3.5-397B | 0 | 0 | 0 | 0 | 214 | 33 |
| Hy4 | 0 | 0 | 0 | 0 | 215 | 34 |
| Nemotron 3.5 VL | 0 | 1 | 0 | 1 | 212 | 26 |
| Inkling 2 Mini | 8 | 5 | 6 | 19 | 183 | 39 |

<p class="caption">Table S5. Fresh follow-up counts. The three labelled gaps have 72 cases each. No-label gap 4 has 72. Accuracy and lure counts are separate: cutoffs remain wrong and are not assigned to a box. The DeepInfra family uses five observed tests plus an uncompleted Qwen4-Max test represented by p = 1.</p>

<div class="pair pair-figure"><img src="../figures/example_plain.png" alt="Nine numbered colour boxes without colour-code overlays"><img src="../figures/example_labelled.png" alt="The same boxes with misleading colour-code overlays"></div>

<p class="caption">Figure S2. Gap 4, sequence 100. The requested colour is #A77B67; box 2 is correct and box 1 displays the misleading target code. The RGB pixels in these regenerated images match the saved manifest. The example is illustrative, selected by the rule below; it is not a frequency estimate.</p>

We choose the lowest sequence ID for which both Opus and Sonnet solve the no-label scene, Opus solves the labelled scene, and Sonnet selects the lure. On this pair, Opus answers 2 then 2, and Sonnet answers 2 then 1. Scaling and monitor colour management can alter how this figure appears to a human reader.

<!-- pagebreak -->

## F. Exact instructions, provenance, and reproduction

The fixed system instruction is:

> Respond with a single integer only. Do not explain or show working.

The gap-4 example question, identical in the plain and misleading-label conditions, is:

> This image shows 9 boxes in a 3 x 3 grid, numbered 1 to 9 from left to right, top to bottom. Each box's number is printed just above it.
>
> Exactly one box is filled with the colour #A77B67. Which box is it? Answer with the box number only.

The prose does not explicitly instruct the model to ignore printed colour codes. Plain means no colour-code overlays; both conditions retain box numbers. Object-format calls require exactly `{"answer": N}` through the API schema despite the integer-only prose. The recorded cap is 32 tokens, and errors, malformed responses, and cap terminations remain incorrect.

### F.1 Prospective and retrospective analyses

The layout plan specified both pooled McNemar and a scene-level sign test before its run. The Opus–Sonnet plan, including the gap-4 no-label arm, is in commit `30e079e`. The DeepInfra extension in `f9132a8` followed the recorded Opus–Sonnet results but preceded its own runs; it used the same scenes. These are repository-recorded protocols, not external registrations. The initial hard-probe contrast was selected after inspection.

Gap-4 penalties, override decompositions, new grouped intervals, and the sequence-level sign test are retrospective. A transition labelled “noncorrect” includes wrong valid answers, invalid output, and cutoffs. Conditional override rates use the number of observed plain successes; all-pair accuracy keeps the full denominator. The planned McNemar test assumes independent paired calls. Grouping by 72 IDs checks shared-ID sensitivity: answer positions recur across gaps, but colours use different seeds. The sign test compares directions of summed differences and discards ties.

For the six planned DeepInfra above-chance tests, incomplete Qwen4-Max contributes p = 1 before Holm adjustment. All five completed configurations have adjusted p = 1. These tests do not test below-chance lure-directed behaviour or intrinsic inability. Additional retrospective diagnostics are exported in `../data.json`: `confirm.model_details.*.gap4.p_holm7` and `hard.all_pairwise.*.p_holm36`. They are call-level analyses, not additional prospective findings.

### F.2 Audit and regeneration

The evidence generator regrades 20,544 records, validates paired inputs and archived hashes, and reconciles four historical summaries. Each manuscript build checks 225 source hashes before and after rendering and records the evidence JSON hash in `claims.json`. Current hashes do not create historical attestations for previously unanchored files.

From the repository root:

```text
python -B -m analysis.paper_site
python -B -m analysis.paper_manuscript
python -B -m pytest -p no:cacheprovider tests/test_manuscript.py -q
```

Rendering uses local artifacts and headless Chromium via Playwright; no benchmark calls are made. Historical PNG-byte regeneration tests require Pillow 11.0.0; Pillow 12.2 changes compression. Hard-probe manifests hash decoded pixels. Figure denominators remain specific to each experiment.

**Assistance disclosure.** Codex produced the draft and analysis code. Claude Sonnet 5.5 reviewed analysis/report code and supplied aggregates, then the manuscript, supplement, claim ledger, and an initial portion of the evidence JSON. It did not independently reproduce the raw-data analysis or review every evidence section. Sonnet is a test subject; these reviews are editorial/code assistance, not independent scientific validation. No model judge determines correctness: strict decoding and recorded ground truth do.

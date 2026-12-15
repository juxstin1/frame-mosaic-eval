# Supplementary Material

### Presentation Sensitivity in Vision–Language Evaluation

<p class="byline">Companion to the working manuscript · 14 December 2026</p>

## A. Saved model configurations

These identifiers and options are read from saved response records, not a current provider catalogue. “None” in the temperature column means the field was omitted. Empty options do not imply identical provider defaults. The original format study includes 18 models; the round-2 panel includes nine. Qwen4-Max did not complete layout or follow-up. Haiku was outside both follow-up plans; no further omission rationale is recorded.

{{model_table}}

The local Gemma identifier refers to the saved local deployment. The archived launcher is required to reconstruct its bare-integer configuration. Hosted model identities do not attest to unchanged weights, identical image preprocessing, or provider enforcement of every requested option. No inference about those hidden properties is used in the paper.

<!-- pagebreak -->

## B. Original matched-768 format results

<div class="format-tables" markdown="1">

{{format_table}}

<p class="caption">Table S1. All selected original models, correct out of 150 per format. “Cap” is the number of output-cap terminations and is a subset of wrong answers. A dash denotes no selected complete run. Valid gains/losses refer only to the 17 paired models and are diagnostic; their denominator does not replace 150.</p>

Selected `table_cells` in `analysis/run_index.json` identify whole runs, never combined retries. Each run has 75 scene groups, each shown with and without labels; bootstrap sampling retains these groups. Both formats retain the integer-only system instruction.

{{format_reconciliation}}

Here, “invalid” combines non-decodable output and cutoffs for transition accounting; exported baseline states keep them separate. A collapsed bootstrap interval at zero successes does not establish population impossibility.

{{cutoff_table}}

<p class="caption">Table S1b. Usage and output checks within selected cap terminations. “Zero reasoning / missing” counts provider-reported zero reasoning or thinking tokens versus absent counters. Digit strings and reported zeros do not establish a hidden computational mechanism. All listed cutoffs have nonempty output.</p>

</div>

<!-- pagebreak -->

## C. Layout and repeat results

{{layout_table}}

<p class="caption">Table S2. Layout accuracy, out of 150 per setting. The right-edge comparison is borders off → on, with frame labels present, out of 24. Every row contains 600 calls on fresh scenes.</p>

{{repeat_table}}

<p class="caption">Table S3. One repeat of the original 150 object-format cases. Changed decoded answers include transitions to or from no valid answer, but two invalid answers both decode to no answer. Gained and lost count correctness changes only. All nine score-change p-values equal 1.0 after Holm adjustment.</p>

The repeat matches saved image hashes, prompts, system instructions, conditions, truth, model identifiers, request options, and temperatures. It does not control hidden provider revisions or establish a stable error probability for each case. Full task-by-grid-size counts are in the [evidence explorer](../evidence.html#layout) and `../data.json` under `layout.task_size`.

<!-- pagebreak -->

## D. Colour-probe profiles and selection

{{hard_table}}

<p class="caption">Table S4. Hard discovery probes. Similar-code reading, fill matching, misleading-label fill matching, and ball localization each have 90 calls; white detection has 72. “Lure” counts selections of the misleading target-code box among 90 labelled scenes. Nominal chance for each nine-box question is 1/9.</p>

{{figure_hard_transitions}}

The hard set followed an easier four-box study and a pilot that selected the ladder endpoints. Every hard cell contains 18 pairs. Haiku falls from 62/90 plain successes to 3/90 with labels, with 85 lure choices; {{haiku_hard_overrides}} follow a correct plain answer. Opus's 39 lure choices include {{opus_hard_overrides}} after correct plain answers and 22 after noncorrect answers. Its concentration of lure choices at difficult gaps is compatible with increased reliance on text, but not exclusively fallback after plain failure. All model–gap transitions are exported in `../label_transitions.csv` and `hard.label_transitions` in the JSON.

Easy-probe totals out of 360 are {{easy_totals}}. Opus and Sonnet both reach the ceiling. Moving from that set to the hard set changes box count, target colours, decoy similarity, and task content together, so the score difference does not isolate any single difficulty manipulation.

<!-- pagebreak -->

## E. Follow-up details and a traceable example

{{confirm_table}}

<p class="caption">Table S5. Fresh follow-up counts. The three labelled gaps have 72 cases each. No-label gap 4 has 72. Accuracy and lure counts are separate: cutoffs remain wrong and are not assigned to a box. The DeepInfra family uses five observed tests plus an uncompleted Qwen4-Max test represented by p = 1.</p>

{{example_pair}}

<p class="caption">Figure S2. Gap 4, sequence {{example_seq}}. The requested colour is {{example_target}}; box {{example_truth}} is correct and box {{example_lure}} displays the misleading target code. The RGB pixels in these regenerated images match the saved manifest. The example is illustrative, selected by the rule below; it is not a frequency estimate.</p>

We choose the lowest sequence ID for which both Opus and Sonnet solve the no-label scene, Opus solves the labelled scene, and Sonnet selects the lure. On this pair, Opus answers {{example_opus_plain}} then {{example_opus_labelled}}, and Sonnet answers {{example_sonnet_plain}} then {{example_sonnet_labelled}}. Scaling and monitor colour management can alter how this figure appears to a human reader.

<!-- pagebreak -->

## F. Exact instructions, provenance, and reproduction

The fixed system instruction is:

> Respond with a single integer only. Do not explain or show working.

The gap-4 example question, identical in the plain and misleading-label conditions, is:

{{example_prompt}}

The prose does not explicitly instruct the model to ignore printed colour codes. Plain means no colour-code overlays; both conditions retain box numbers. Object-format calls require exactly `{"answer": N}` through the API schema despite the integer-only prose. The recorded cap is 32 tokens, and errors, malformed responses, and cap terminations remain incorrect.

### F.1 Prospective and retrospective analyses

The layout plan specified both pooled McNemar and a scene-level sign test before its run. The Opus–Sonnet plan, including the gap-4 no-label arm, is in commit `30e079e`. The DeepInfra extension in `f9132a8` followed the recorded Opus–Sonnet results but preceded its own runs; it used the same scenes. These are repository-recorded protocols, not external registrations. The initial hard-probe contrast was selected after inspection.

Gap-4 penalties, override decompositions, new grouped intervals, and the sequence-level sign test are retrospective. A transition labelled “noncorrect” includes wrong valid answers, invalid output, and cutoffs. Conditional override rates use the number of observed plain successes; all-pair accuracy keeps the full denominator. The planned McNemar test assumes independent paired calls. Grouping by 72 IDs checks shared-ID sensitivity: answer positions recur across gaps, but colours use different seeds. The sign test compares directions of summed differences and discards ties.

For the six planned DeepInfra above-chance tests, incomplete Qwen4-Max contributes p = 1 before Holm adjustment. All five completed configurations have adjusted p = 1. These tests do not test below-chance lure-directed behaviour or intrinsic inability. Additional retrospective diagnostics are exported in `../data.json`: `confirm.model_details.*.gap4.p_holm7` and `hard.all_pairwise.*.p_holm36`. They are call-level analyses, not additional prospective findings.

### F.2 Audit and regeneration

The evidence generator regrades {{total_responses}} records, validates paired inputs and archived hashes, and reconciles four historical summaries. Each manuscript build checks {{source_hash_count}} source hashes before and after rendering and records the evidence JSON hash in `claims.json`. Current hashes do not create historical attestations for previously unanchored files.

From the repository root:

```text
python -B -m analysis.paper_site
python -B -m analysis.paper_manuscript
python -B -m pytest -p no:cacheprovider tests/test_manuscript.py -q
```

Rendering uses local artifacts and headless Chromium via Playwright; no benchmark calls are made. Historical PNG-byte regeneration tests require Pillow 11.0.0; Pillow 12.2 changes compression. Hard-probe manifests hash decoded pixels. Figure denominators remain specific to each experiment.

**Assistance disclosure.** Codex produced the draft and analysis code. Claude Sonnet 5.5 reviewed analysis/report code and supplied aggregates, then the manuscript, supplement, claim ledger, and an initial portion of the evidence JSON. It did not independently reproduce the raw-data analysis or review every evidence section. Sonnet is a test subject; these reviews are editorial/code assistance, not independent scientific validation. No model judge determines correctness: strict decoding and recorded ground truth do.

# Presentation Sensitivity in Vision–Language Evaluation

### When Misleading Labels Override Correct Colour Answers

<p class="byline">Working manuscript · 14 December 2026 · Author and affiliation details pending</p>

## Abstract

Misleading text can redirect a correct colour answer to the wrong box. We study this transition using {{total_responses}} saved responses from synthetic colour probes and frame mosaics, including repeated conditions. Supporting experiments show large answer-format shifts dominated by 32-token cutoffs, and a border intervention that repairs {{edge_gain}} targeted right-edge responses and breaks none; across all labelled scenes it repairs {{full_border_gain}} and breaks {{full_border_loss}}. The principal result concerns misleading colour codes. A fresh, prospectively specified comparison yields {{opus_confirm}}/216 correct for Opus 5.5 and {{sonnet_confirm}}/216 for Sonnet 5.5 as configured, a {{confirm_difference_pp}}-point difference (retrospective grouped 95% interval {{confirm_ci_pp}}). Retrospective analysis of 72 matched gap-4 pairs reveals the transition behind this separation: Sonnet selects the misleading code on {{sonnet_lure_losses}} of {{sonnet_plain}} scenes it previously answered correctly, Kimi on all {{kimi_plain}}, and Opus on one of {{opus_plain}}. Opus's remaining nine losses comprise five other wrong answers and four cutoffs. An exploratory difficulty ladder shows overrides at easier colour separations for Kimi and Haiku, and later for Opus. The central finding is loss of demonstrated task success after labels are added: Sonnet falls from {{sonnet_plain}}/72 to {{sonnet_labelled}}/72, with {{sonnet_lure_losses}} of its {{sonnet_losses}} losses directed to the printed target code.

## 1. Introduction

A model may follow a printed colour code after failing to answer from colour alone. It may also follow that code on a scene it answered correctly without the text. These outcomes have different implications for interpreting a misleading-label score. The first is compatible with fallback under uncertainty; the second directly demonstrates that a presentation change can overturn an observed correct answer.

We call the second transition an **observed override**: a correct answer without colour-code labels becomes a choice of the misleading target-code box. This is an operational definition based on paired responses. We separately count lure choices after a noncorrect no-label response. The distinction can be measured without reconstructing a model's internal perceptual state.

Our central experiment adds misleading hex-code labels to colour-matching images, with a fresh targeted follow-up and a matched no-label control. The larger programme also compares integer and single-field object response schemas and crosses frame-number labels with tile borders. Those supporting interventions show how output validity and spatial presentation affect recorded success. Each experiment retains its own denominator.

The contribution is a paired account of when correct answers become text-directed errors, supported by archived requests, strict regrading, and a prospectively specified model comparison. The override decomposition is retrospective. Prior work already establishes typographic and Stroop-like vulnerabilities; our emphasis is the within-scene transition and its variation across colour difficulty and saved configurations.

<!-- pagebreak -->

## 2. Related work and scope

**Image grids.** Kim et al. [1] represent video frames as a single grid image for video question answering. Their discussion includes the loss of spatial detail from image preprocessing. Our mosaics use synthetic localization and counting tasks to inspect specific errors under matched image dimensions. They do not evaluate natural-video comprehension or establish that a grid is equivalent to separately supplied frames.

**Text inside images.** Goh et al. [9] documented typographic attacks on CLIP in 2021. SCAM [2] evaluates typographic robustness using real-world images and paired variants, including images without misleading text. Teker et al. [3] study visual Stroop conflicts and examine both behaviour and internal representations. Text–visual conflict is therefore established prior work. Our narrower setting uses nine-box hex-to-colour matching with controlled colour differences, a specific deployed-model panel, and a fresh targeted follow-up. It is a behavioural extension, not a claim to have identified a new internal mechanism.

**Statistical interpretation.** We use paired correctness contrasts associated with McNemar’s test [4] and Holm adjustment [5] where a test family is specified. We accompany selected effects with grouped bootstrap intervals. A non-significant contrast is not interpreted as equivalence [6]. This distinction is especially important for the nearly saturated no-label control.

## 3. Experimental design

{{inventory_table}}

<p class="caption">Table 1. Selected completed observations. The total is a response count, not an independent-scene count. Pilots, separate thinking runs, incomplete attempts, and superseded retries are outside these denominators.</p>

### 3.1 Inputs and model configurations

The format comparison has 35 model–format cells across 18 saved model identifiers; 17 models have both formats. The later panel contains Opus 5.5, Sonnet 5.5, Haiku 5.5, Kimi K3.1 Pro, Qwen4-Max, Qwen3.5-397B, Hy4, Nemotron 3.5 VL, and Inkling 2 Mini. Actual coverage varies by experiment (Table 1). All analyzed calls supply one 768 × 768 image and use a 32-token output cap. Mosaics are resized with Pillow LANCZOS; colour-probe images are drawn directly at the input resolution.

Non-Claude calls request temperature 0; Claude calls omit temperature. Opus requests low effort, Sonnet uses `between_tools`, and Haiku requests disabled thinking. The provider documents `between_tools` as disabling up-front thinking [10]; these calls use no tools. DeepInfra hosts the six non-Claude round-2 configurations. Supplement A lists saved identifiers and options. Reasoning controls and provider defaults are not matched across the panel.

<!-- pagebreak -->

### 3.2 Pairing, tasks, and exclusions

The original mosaic cases cover first-red-frame localization, red-star localization, and counting yellow-star frames at 4, 9, 16, 36, and 64 frames. Each task–size cell has five sequence IDs, shown with and without frame-number labels: 75 scene groups and 150 calls per model–format cell. The schema intervention leaves the image, question, system prompt, and truth matched.

The fresh layout study uses 16, 25, 36, 49, and 64 frames with ten fresh scenes per task–size cell. Each scene appears under four label × border settings, producing 600 calls per model. The targeted right-edge subset contains 24 localization scenes with the answer object’s horizontal centre beyond 0.67 of its frame width. This subset and the primary comparison were defined before the layout run.

The hard colour set contains nine boxes and five probe families: similar-code reading, hex-to-fill matching, fill matching with misleading codes, coloured-ball localization, and pure-white detection. Four families have five difficulty levels; pure-white detection has four. Eighteen sequence IDs produce 432 calls per model. Nominal colour separation uses CIEDE2000 [7]. In colour clouds, every pair is at least the nominal gap apart and the target’s nearest neighbour lies within 1.5 times that gap; the nominal gap is not an exact target–distractor distance.

The follow-up uses fresh sequence IDs 100–171, with 72 labelled scenes at each gap 6, 4, and 3, plus 72 unlabelled scenes at gap 4. Each box is the answer eight times per condition. Sequence IDs share answer positions across gaps, but the generator draws new colours using gap-specific seeds; these are not the same image at three difficulties. Every colour-code label is wrong, and one distractor displays the requested target code. At gap 4, fills, positions, target, and question match across plain/labelled pairs. Box numbers remain in both.

Qwen4-Max is excluded after four incomplete layout attempts (timeouts and HTTP 429/500) and two follow-up timeouts. The extension allowed one rerun before exclusion, regardless of partial accuracy. Whole completed runs replace failures; partial runs are never concatenated. Completion-based selection can still favour configurations with reliable service. Haiku was not included in the targeted Opus–Sonnet plan or the later six-model DeepInfra extension; no further rationale for its omission is recorded.

### 3.3 Scoring and inference

A correct response must terminate normally and decode as exactly the requested integer or an object containing only an integer `answer` field. Extra text or fields, booleans, invalid output, and token-cap terminations count as wrong. We independently regrade saved raw answers and check the extraction against the stored provider response. All intended calls remain in the denominator of each selected completed run.

The primary follow-up contrast is Opus versus Sonnet over 216 labelled cases, using the planned exact two-sided McNemar test. It does not alone identify a label-specific effect. Six DeepInfra above-chance tests use one-sided binomial tests against 1/9 with Holm correction; the uncompleted Qwen4-Max test contributes p = 1. Layout prospectively specified both pooled McNemar and a scene-level sign test holding the model panel together. We emphasize the latter because models share scenes.

All new intervals, gap-4 label-effect contrasts, and the follow-up sequence-level sign test are retrospective. New contrasts use 10,000 percentile bootstrap samples (seed 20261214), grouping follow-up conditions by sequence ID within answer-position strata and keeping plain/labelled pairs together. Layout resamples its 24 targeted scenes with models fixed. Original format and repeat intervals use 4,000 scene-group samples within task–size strata (seed 20261211). Intervals describe the sampled synthetic design, not variation across providers, model versions, or natural-image tasks.

<!-- pagebreak -->

## 4. Results

### 4.1 A fresh follow-up separates configured models on labelled scenes

The easy colour set saturates at 360/360 for Opus and Sonnet. The harder set spreads total scores from {{hard_min}} to {{hard_max}} out of 432. Its aggregate Opus–Sonnet difference is 295 versus 281 (37 versus 23 discordant responses; unadjusted p ≈ 0.09). A misleading-label-specific difference suggested the targeted follow-up. That discovery was made after inspection; the follow-up question and decision rule were then recorded before collecting its fresh scenes.

On 216 labelled cases, Opus as configured scores {{opus_confirm}} and Sonnet {{sonnet_confirm}}: a {{confirm_difference_pp}}-point difference (retrospective grouped 95% interval {{confirm_ci_pp}}). Summing the three gaps within each sequence ID favours Opus on {{sequence_sign_positive}} IDs and Sonnet on {{sequence_sign_negative}}, with {{sequence_sign_ties}} ties (retrospective sign-test p = {{sequence_sign_p}}). The planned call-level McNemar test gives p = {{confirm_p}} ({{confirm_gain}} versus {{confirm_loss}} discordant calls). Table 2 shows increasing separation as colour differences narrow.

{{figure_conflict}}

{{difficulty_table}}

<p class="caption">Table 2. Correct answers out of 72 per nominal CIEDE2000 gap in the fresh labelled follow-up. Smaller gaps are more difficult. Opus has 2, 4, and 6 cutoffs at gaps 6, 4, and 3 respectively; those remain wrong.</p>

The five completed DeepInfra configurations score 0–19/216 and choose the misleading box 183–215 times. None exceeds the planned above-chance criterion after six-test adjustment. Their errors concentrate on a specific distractor. The paired control below tests whether those lure choices replace answers that were correct without labels.

<!-- pagebreak -->

### 4.2 Misleading labels override previously correct answers

At gap 4, Sonnet selects the lure on {{sonnet_lure_losses}} of {{sonnet_plain}} previously correct scenes ({{sonnet_override_percent}}%), Kimi on all {{kimi_plain}} ({{kimi_override_percent}}%), and Opus on one of {{opus_plain}} ({{opus_override_percent}}%). Across all 72 pairs, accuracy falls {{sonnet_plain}}→{{sonnet_labelled}} for Sonnet, {{kimi_plain}}→{{kimi_labelled}} for Kimi, and {{opus_plain}}→{{opus_labelled}} for Opus. The Sonnet–Opus difference in scored penalties is {{interaction_pp}} points (retrospective paired 95% interval {{interaction_ci_pp}}).

{{figure_override}}

{{loss_table}}

<p class="caption">Table 3. Outcomes of previously correct gap-4 scenes after adding misleading labels. Counts partition each model’s losses; no completed model gains a correct answer on this pairing. Invalid-output losses are zero for these three models.</p>

The transitions differ beyond aggregate accuracy. Sonnet directs {{sonnet_lure_losses}} of {{sonnet_losses}} losses to the lure; Kimi directs all {{kimi_losses}} there. Opus's ten losses comprise one lure choice, five other wrong choices, and four cutoffs. Conditional rates describe the scenes solved in the observed plain call; Table 3 retains the full loss accounting.

The exploratory hard ladder gives this pattern a difficulty axis (Supplement D; 18 pairs per cell). At gap 3, Sonnet falls 17→3, with 14 of 15 lure choices replacing correct plain answers. At gap 12, Kimi falls 18→10 with eight overrides, and Haiku 18→3 with fifteen. Opus shows fewer overrides at wider gaps, but also overrides five of 18 correct answers at gap 3, six of eight at gap 1, and all five at gap 0.5. Its pattern is delayed override, not exclusive fallback after failure.

<!-- pagebreak -->

### 4.3 Output validity explains the largest answer-format shifts

Kimi changes from {{kimi_integer}}/150 correct with the integer schema to {{kimi_object}}/150 with the object schema. All {{kimi_rescued}} newly correct cases previously had invalid output or a cutoff. Haiku changes from {{haiku_integer}} to {{haiku_object}}, with all {{haiku_rescued}} gains coming from invalid or truncated outputs. Sonnet changes from {{sonnet_integer}} to {{sonnet_object}}: {{sonnet_rescued}} gains come from invalid or truncated outputs and one from a valid wrong answer. The effect reverses for Mistral, which falls from {{mistral_integer}} to {{mistral_object}}; {{mistral_lost_invalid}} previously correct cases become invalid.

{{figure_format}}

Smaller shifts also occur among valid answers. MiMo’s net change is {{mimo_change}}/150, comprising two gains and twelve losses. Nemotron gains ten and loses none. The full transition decomposition retains invalid answers and cutoffs in the 150-call denominator.

Saved usage reports 32 tokens for all 150 Kimi, 147 Haiku, and 146 Sonnet integer cutoffs; 150, 147, and 145 respectively contain only digits. All report zero reasoning/thinking tokens. Mistral and Qwen3-VL have 114 and 65 object cutoffs, each reporting 32 tokens with reasoning counters absent (Supplement B). The largest format swings are therefore recorded output failures. Whether a larger cap resolves those failures remains a direct experimental question.

<!-- pagebreak -->

### 4.4 Borders reduce targeted right-edge errors

On the 24 right-edge scenes with frame-number labels, borders repair {{edge_gain}} responses and break {{edge_loss}} across eight models. Holding the model panel together, {{edge_better}} scenes improve, none worsen, and ten tie. The exact two-sided scene sign test gives p = {{edge_scene_p}}. The panel’s mean improvement is {{edge_difference_pp}} percentage points, with a retrospective scene-bootstrap 95% interval of {{edge_ci_pp}} points.

{{figure_layout}}

Across all 150 scenes with frame labels, borders repair {{full_border_gain}} responses and break {{full_border_loss}}, net {{full_border_net}}/1,200 model–scene pairs ({{full_border_pp}} points). Hy4 gains eight and loses eight. Without labels, only Kimi's border effect passes the eight-model Holm family; Nemotron changes 89→88 and Inkling 69→72. The largest improvement is concentrated in the targeted right-edge subset.

Labels also help after borders are present. Haiku changes from 105 to 144 correct out of 150, Nemotron from 88 to 129, Inkling from 72 to 124, and Qwen3.5 from 126 to 142. These four paired differences pass Holm correction across the eight models' label effects with borders present.

Opus totals {{opus_layout}}/600, Kimi {{kimi_layout}}, and Sonnet {{sonnet_layout}}. Opus remains near the ceiling through the tested 64-frame grid. Each task–size–setting cell contains ten scenes; even 10/10 has a marginal 95% Wilson lower bound near 72% [8].

<!-- pagebreak -->

## 5. Discussion and limitations

The central distinction is between a lure choice after a failed plain answer and a lure choice that replaces a correct one. The latter is common for Sonnet and Kimi at gap 4, and rare for Opus. Kimi's {{kimi_layout}}/600 layout score, above Sonnet's {{sonnet_layout}}, further illustrates why a mosaic ranking does not predict resistance to misleading colour codes.

**Interpretation and controls.** “Override” denotes the measured response transition, not proof that a latent visual representation was overwritten. One correct plain answer can include guessing or run variation. Opus also overrides correct answers at the hardest gaps, so the records do not establish a policy of using text only when vision fails. Without matched neutral and truthful overlays, semantic conflict remains entangled with visual text coverage. The prompt never warns that labels may lie; a prior that printed codes are reliable is an alternative explanation. Truthful labels would measure performance with aligned cues, while neutral overlays would estimate disruption without the target-code lure.

**Protocol and sampling.** Models use unequal reasoning settings and a 32-token cap; Opus's four gap-4 cutoffs count as losses. Integer-only system prose also conflicts with the object schema, a prose–schema tension. Cap and schema-consistent-prose controls are unfinished. The model panel is selected, hard cells contain 18 pairs, and override analyses are retrospective. Shared cases constrain independence; 72/72 versus 70/72 does not prove equivalent colour perception. One repeat produces 1–25 changed answers per model without a Holm-significant score shift; small valid-answer format changes may include such variation. Human perception, natural-image transfer, and a maximum frame-capacity threshold were not tested.

**Use of language-model assistance.** Codex generated analysis code and draft prose. Claude Sonnet 5.5 reviewed code, supplied aggregates, and a draft; Sonnet is also an evaluated model. That assistance is not an independent scientific endorsement. Numerical claims are checked against saved records with deterministic code; review suggestions are not used to grade model answers. Supplement F records the review's limited coverage.

## 6. Conclusion

Misleading labels frequently overturn answers that were correct on the same colour scene without labels. At gap 4, this redirects 41 of Sonnet's 70 correct answers and all 47 of Kimi's, compared with one of Opus's 72. The exploratory ladder shows that Opus also exhibits this behaviour as colour differences narrow. The measured distinction is when and how often an observed correct answer becomes text-directed.

## References

{{references}}

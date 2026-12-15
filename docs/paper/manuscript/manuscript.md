# Presentation Sensitivity in Vision–Language Evaluation

### When Misleading Labels Override Correct Colour Answers

<p class="byline">Working manuscript · 14 December 2026 · Author and affiliation details pending</p>

## Abstract

Misleading text can redirect a correct colour answer to the wrong box. We study this transition using 20,544 saved responses from synthetic colour probes and frame mosaics, including repeated conditions. Supporting experiments show large answer-format shifts dominated by 32-token cutoffs, and a border intervention that repairs 43 targeted right-edge responses and breaks none; across all labelled scenes it repairs 99 and breaks 40. The principal result concerns misleading colour codes. A fresh, prospectively specified comparison yields 176/216 correct for Opus 5.5 and 93/216 for Sonnet 5.5 as configured, a 38.4-point difference (retrospective grouped 95% interval 32.4–44.4). Retrospective analysis of 72 matched gap-4 pairs reveals the transition behind this separation: Sonnet selects the misleading code on 41 of 70 scenes it previously answered correctly, Kimi on all 47, and Opus on one of 72. Opus's remaining nine losses comprise five other wrong answers and four cutoffs. An exploratory difficulty ladder shows overrides at easier colour separations for Kimi and Haiku, and later for Opus. The central finding is loss of demonstrated task success after labels are added: Sonnet falls from 70/72 to 27/72, with 41 of its 43 losses directed to the printed target code.

## 1. Introduction

A model may follow a printed colour code after failing to answer from colour alone. It may also follow that code on a scene it answered correctly without the text. These outcomes have different implications for interpreting a misleading-label score. The first is compatible with fallback under uncertainty; the second directly demonstrates that a presentation change can overturn an observed correct answer.

We call the second transition an **observed override**: a correct answer without colour-code labels becomes a choice of the misleading target-code box. This is an operational definition based on paired responses. We separately count lure choices after a noncorrect no-label response. The distinction can be measured without reconstructing a model's internal perceptual state.

Our central experiment adds misleading hex-code labels to colour-matching images, with a fresh targeted follow-up and a matched no-label control. The larger programme also compares integer and single-field object response schemas and crosses frame-number labels with tile borders. Those supporting interventions show how output validity and spatial presentation affect recorded success. Each experiment retains its own denominator.

The contribution is a paired account of when correct answers become text-directed errors, supported by archived requests, strict regrading, and a prospectively specified model comparison. The override decomposition is retrospective. Prior work already establishes typographic and Stroop-like vulnerabilities; our emphasis is the within-scene transition and its variation across colour difficulty and saved configurations.

<!-- pagebreak -->

## 2. Related work and scope

**Image grids.** Kim et al. [1](#ref-1) represent video frames as a single grid image for video question answering. Their discussion includes the loss of spatial detail from image preprocessing. Our mosaics use synthetic localization and counting tasks to inspect specific errors under matched image dimensions. They do not evaluate natural-video comprehension or establish that a grid is equivalent to separately supplied frames.

**Text inside images.** Goh et al. [9](#ref-9) documented typographic attacks on CLIP in 2021. SCAM [2](#ref-2) evaluates typographic robustness using real-world images and paired variants, including images without misleading text. Teker et al. [3](#ref-3) study visual Stroop conflicts and examine both behaviour and internal representations. Text–visual conflict is therefore established prior work. Our narrower setting uses nine-box hex-to-colour matching with controlled colour differences, a specific deployed-model panel, and a fresh targeted follow-up. It is a behavioural extension, not a claim to have identified a new internal mechanism.

**Statistical interpretation.** We use paired correctness contrasts associated with McNemar’s test [4](#ref-4) and Holm adjustment [5](#ref-5) where a test family is specified. We accompany selected effects with grouped bootstrap intervals. A non-significant contrast is not interpreted as equivalence [6](#ref-6). This distinction is especially important for the nearly saturated no-label control.

## 3. Experimental design

| Experiment | Selected coverage | Responses | Shared structure |
| --- | --- | --- | --- |
| Formats | 35 model–format cells | 5,250 | 75 scene groups; two label settings |
| Fresh layout | 8 models × 600 calls | 4,800 | 150 scenes; four settings |
| Repeat | 9 models × 150 calls | 1,350 | Reuses original cases |
| Easy colour | 9 models × 360 calls | 3,240 | 20 sequence IDs |
| Hard colour | 9 models × 432 calls | 3,888 | 18 sequence IDs |
| Label follow-up | 7 models × 288 calls | 2,016 | 72 fresh sequence IDs |

<p class="caption">Table 1. Selected completed observations. The total is a response count, not an independent-scene count. Pilots, separate thinking runs, incomplete attempts, and superseded retries are outside these denominators.</p>

### 3.1 Inputs and model configurations

The format comparison has 35 model–format cells across 18 saved model identifiers; 17 models have both formats. The later panel contains Opus 5.5, Sonnet 5.5, Haiku 5.5, Kimi K3.1 Pro, Qwen4-Max, Qwen3.5-397B, Hy4, Nemotron 3.5 VL, and Inkling 2 Mini. Actual coverage varies by experiment (Table 1). All analyzed calls supply one 768 × 768 image and use a 32-token output cap. Mosaics are resized with Pillow LANCZOS; colour-probe images are drawn directly at the input resolution.

Non-Claude calls request temperature 0; Claude calls omit temperature. Opus requests low effort, Sonnet uses `between_tools`, and Haiku requests disabled thinking. The provider documents `between_tools` as disabling up-front thinking [10](#ref-10); these calls use no tools. DeepInfra hosts the six non-Claude round-2 configurations. Supplement A lists saved identifiers and options. Reasoning controls and provider defaults are not matched across the panel.

<!-- pagebreak -->

### 3.2 Pairing, tasks, and exclusions

The original mosaic cases cover first-red-frame localization, red-star localization, and counting yellow-star frames at 4, 9, 16, 36, and 64 frames. Each task–size cell has five sequence IDs, shown with and without frame-number labels: 75 scene groups and 150 calls per model–format cell. The schema intervention leaves the image, question, system prompt, and truth matched.

The fresh layout study uses 16, 25, 36, 49, and 64 frames with ten fresh scenes per task–size cell. Each scene appears under four label × border settings, producing 600 calls per model. The targeted right-edge subset contains 24 localization scenes with the answer object’s horizontal centre beyond 0.67 of its frame width. This subset and the primary comparison were defined before the layout run.

The hard colour set contains nine boxes and five probe families: similar-code reading, hex-to-fill matching, fill matching with misleading codes, coloured-ball localization, and pure-white detection. Four families have five difficulty levels; pure-white detection has four. Eighteen sequence IDs produce 432 calls per model. Nominal colour separation uses CIEDE2000 [7](#ref-7). In colour clouds, every pair is at least the nominal gap apart and the target’s nearest neighbour lies within 1.5 times that gap; the nominal gap is not an exact target–distractor distance.

The follow-up uses fresh sequence IDs 100–171, with 72 labelled scenes at each gap 6, 4, and 3, plus 72 unlabelled scenes at gap 4. Each box is the answer eight times per condition. Sequence IDs share answer positions across gaps, but the generator draws new colours using gap-specific seeds; these are not the same image at three difficulties. Every colour-code label is wrong, and one distractor displays the requested target code. At gap 4, fills, positions, target, and question match across plain/labelled pairs. Box numbers remain in both.

Qwen4-Max is excluded after four incomplete layout attempts (timeouts and HTTP 429/500) and two follow-up timeouts. The extension allowed one rerun before exclusion, regardless of partial accuracy. Whole completed runs replace failures; partial runs are never concatenated. Completion-based selection can still favour configurations with reliable service. Haiku was not included in the targeted Opus–Sonnet plan or the later six-model DeepInfra extension; no further rationale for its omission is recorded.

### 3.3 Scoring and inference

A correct response must terminate normally and decode as exactly the requested integer or an object containing only an integer `answer` field. Extra text or fields, booleans, invalid output, and token-cap terminations count as wrong. We independently regrade saved raw answers and check the extraction against the stored provider response. All intended calls remain in the denominator of each selected completed run.

The primary follow-up contrast is Opus versus Sonnet over 216 labelled cases, using the planned exact two-sided McNemar test. It does not alone identify a label-specific effect. Six DeepInfra above-chance tests use one-sided binomial tests against 1/9 with Holm correction; the uncompleted Qwen4-Max test contributes p = 1. Layout prospectively specified both pooled McNemar and a scene-level sign test holding the model panel together. We emphasize the latter because models share scenes.

All new intervals, gap-4 label-effect contrasts, and the follow-up sequence-level sign test are retrospective. New contrasts use 10,000 percentile bootstrap samples (seed 20261214), grouping follow-up conditions by sequence ID within answer-position strata and keeping plain/labelled pairs together. Layout resamples its 24 targeted scenes with models fixed. Original format and repeat intervals use 4,000 scene-group samples within task–size strata (seed 20261211). Intervals describe the sampled synthetic design, not variation across providers, model versions, or natural-image tasks.

<!-- pagebreak -->

## 4. Results

### 4.1 A fresh follow-up separates configured models on labelled scenes

The easy colour set saturates at 360/360 for Opus and Sonnet. The harder set spreads total scores from 115 to 295 out of 432. Its aggregate Opus–Sonnet difference is 295 versus 281 (37 versus 23 discordant responses; unadjusted p ≈ 0.09). A misleading-label-specific difference suggested the targeted follow-up. That discovery was made after inspection; the follow-up question and decision rule were then recorded before collecting its fresh scenes.

On 216 labelled cases, Opus as configured scores 176 and Sonnet 93: a 38.4-point difference (retrospective grouped 95% interval 32.4–44.4). Summing the three gaps within each sequence ID favours Opus on 58 IDs and Sonnet on 3, with 11 ties (retrospective sign-test p = 3.29e-14). The planned call-level McNemar test gives p = 4.70e-20 (89 versus 6 discordant calls). Table 2 shows increasing separation as colour differences narrow.

<figure class=""><img src="../figures/03_misleading_labels.svg" alt="Figure 1. Outcomes on 216 fresh misleading-label cases per completed model. Each response is correct, a choice of the misleading target-code box, or another outcome. The final category includes invalid answers and token cutoffs. The dotted line is the 24-success expectation under uniform guessing."><figcaption>Figure 1. Outcomes on 216 fresh misleading-label cases per completed model. Each response is correct, a choice of the misleading target-code box, or another outcome. The final category includes invalid answers and token cutoffs. The dotted line is the 24-success expectation under uniform guessing.</figcaption></figure>

| Model | Gap 6 /72 | Gap 4 /72 | Gap 3 /72 | All labelled /216 |
| --- | --- | --- | --- | --- |
| Opus 5.5 | 68 | 62 | 46 | 176 |
| Sonnet 5.5 | 56 | 27 | 10 | 93 |

<p class="caption">Table 2. Correct answers out of 72 per nominal CIEDE2000 gap in the fresh labelled follow-up. Smaller gaps are more difficult. Opus has 2, 4, and 6 cutoffs at gaps 6, 4, and 3 respectively; those remain wrong.</p>

The five completed DeepInfra configurations score 0–19/216 and choose the misleading box 183–215 times. None exceeds the planned above-chance criterion after six-test adjustment. Their errors concentrate on a specific distractor. The paired control below tests whether those lure choices replace answers that were correct without labels.

<!-- pagebreak -->

### 4.2 Misleading labels override previously correct answers

At gap 4, Sonnet selects the lure on 41 of 70 previously correct scenes (58.6%), Kimi on all 47 (100.0%), and Opus on one of 72 (1.4%). Across all 72 pairs, accuracy falls 70→27 for Sonnet, 47→0 for Kimi, and 72→62 for Opus. The Sonnet–Opus difference in scored penalties is 45.8 points (retrospective paired 95% interval 33.3–56.9).

<figure class=""><img src="../figures/08_override_on_solved_scenes.svg" alt="Figure 2. Previously correct gap-4 answers redirected to the misleading box. Numerators count correct-to-lure transitions; denominators count correct no-label answers, shown beside each bar. Each model received 72 pairs. This retrospective conditional description complements the full-denominator accuracies."><figcaption>Figure 2. Previously correct gap-4 answers redirected to the misleading box. Numerators count correct-to-lure transitions; denominators count correct no-label answers, shown beside each bar. Each model received 72 pairs. This retrospective conditional description complements the full-denominator accuracies.</figcaption></figure>

| Model | Correct → wrong | To misleading code | Other wrong box | Token cutoff |
| --- | --- | --- | --- | --- |
| Opus 5.5 | 10 | 1 | 5 | 4 |
| Sonnet 5.5 | 43 | 41 | 2 | 0 |
| Kimi K3.1 Pro | 47 | 47 | 0 | 0 |

<p class="caption">Table 3. Outcomes of previously correct gap-4 scenes after adding misleading labels. Counts partition each model’s losses; no completed model gains a correct answer on this pairing. Invalid-output losses are zero for these three models.</p>

The transitions differ beyond aggregate accuracy. Sonnet directs 41 of 43 losses to the lure; Kimi directs all 47 there. Opus's ten losses comprise one lure choice, five other wrong choices, and four cutoffs. Conditional rates describe the scenes solved in the observed plain call; Table 3 retains the full loss accounting.

The exploratory hard ladder gives this pattern a difficulty axis (Supplement D; 18 pairs per cell). At gap 3, Sonnet falls 17→3, with 14 of 15 lure choices replacing correct plain answers. At gap 12, Kimi falls 18→10 with eight overrides, and Haiku 18→3 with fifteen. Opus shows fewer overrides at wider gaps, but also overrides five of 18 correct answers at gap 3, six of eight at gap 1, and all five at gap 0.5. Its pattern is delayed override, not exclusive fallback after failure.

<!-- pagebreak -->

### 4.3 Output validity explains the largest answer-format shifts

Kimi changes from 0/150 correct with the integer schema to 137/150 with the object schema. All 137 newly correct cases previously had invalid output or a cutoff. Haiku changes from 3 to 124, with all 121 gains coming from invalid or truncated outputs. Sonnet changes from 0 to 135: 134 gains come from invalid or truncated outputs and one from a valid wrong answer. The effect reverses for Mistral, which falls from 88 to 21; 68 previously correct cases become invalid.

<figure class="format-figure"><img src="../figures/01_format_decomposition.svg" alt="Figure 3. Object-minus-integer score decomposition on 150 matched cases per format. Red bars count net transitions involving invalid output or a cutoff; teal bars count net correctness transitions among cases valid in both formats. The components sum to the total score change."><figcaption>Figure 3. Object-minus-integer score decomposition on 150 matched cases per format. Red bars count net transitions involving invalid output or a cutoff; teal bars count net correctness transitions among cases valid in both formats. The components sum to the total score change.</figcaption></figure>

Smaller shifts also occur among valid answers. MiMo’s net change is -10/150, comprising two gains and twelve losses. Nemotron gains ten and loses none. The full transition decomposition retains invalid answers and cutoffs in the 150-call denominator.

Saved usage reports 32 tokens for all 150 Kimi, 147 Haiku, and 146 Sonnet integer cutoffs; 150, 147, and 145 respectively contain only digits. All report zero reasoning/thinking tokens. Mistral and Qwen3-VL have 114 and 65 object cutoffs, each reporting 32 tokens with reasoning counters absent (Supplement B). The largest format swings are therefore recorded output failures. Whether a larger cap resolves those failures remains a direct experimental question.

<!-- pagebreak -->

### 4.4 Borders reduce targeted right-edge errors

On the 24 right-edge scenes with frame-number labels, borders repair 43 responses and break 0 across eight models. Holding the model panel together, 14 scenes improve, none worsen, and ten tie. The exact two-sided scene sign test gives p = 1.22e-04. The panel’s mean improvement is 22.4 percentage points, with a retrospective scene-bootstrap 95% interval of 12.0–33.9 points.

<figure class=""><img src="../figures/02_layout_borders.svg" alt="Figure 4. Correct responses on 24 targeted right-edge scenes with frame-number labels. Each model receives the same paired scenes. Across all labelled scenes the intervention repairs 99 responses and breaks 40."><figcaption>Figure 4. Correct responses on 24 targeted right-edge scenes with frame-number labels. Each model receives the same paired scenes. Across all labelled scenes the intervention repairs 99 responses and breaks 40.</figcaption></figure>

Across all 150 scenes with frame labels, borders repair 99 responses and break 40, net 59/1,200 model–scene pairs (4.9 points). Hy4 gains eight and loses eight. Without labels, only Kimi's border effect passes the eight-model Holm family; Nemotron changes 89→88 and Inkling 69→72. The largest improvement is concentrated in the targeted right-edge subset.

Labels also help after borders are present. Haiku changes from 105 to 144 correct out of 150, Nemotron from 88 to 129, Inkling from 72 to 124, and Qwen3.5 from 126 to 142. These four paired differences pass Holm correction across the eight models' label effects with borders present.

Opus totals 596/600, Kimi 545, and Sonnet 525. Opus remains near the ceiling through the tested 64-frame grid. Each task–size–setting cell contains ten scenes; even 10/10 has a marginal 95% Wilson lower bound near 72% [8](#ref-8).

<!-- pagebreak -->

## 5. Discussion and limitations

The central distinction is between a lure choice after a failed plain answer and a lure choice that replaces a correct one. The latter is common for Sonnet and Kimi at gap 4, and rare for Opus. Kimi's 545/600 layout score, above Sonnet's 525, further illustrates why a mosaic ranking does not predict resistance to misleading colour codes.

**Interpretation and controls.** “Override” denotes the measured response transition, not proof that a latent visual representation was overwritten. One correct plain answer can include guessing or run variation. Opus also overrides correct answers at the hardest gaps, so the records do not establish a policy of using text only when vision fails. Without matched neutral and truthful overlays, semantic conflict remains entangled with visual text coverage. The prompt never warns that labels may lie; a prior that printed codes are reliable is an alternative explanation. Truthful labels would measure performance with aligned cues, while neutral overlays would estimate disruption without the target-code lure.

**Protocol and sampling.** Models use unequal reasoning settings and a 32-token cap; Opus's four gap-4 cutoffs count as losses. Integer-only system prose also conflicts with the object schema, a prose–schema tension. Cap and schema-consistent-prose controls are unfinished. The model panel is selected, hard cells contain 18 pairs, and override analyses are retrospective. Shared cases constrain independence; 72/72 versus 70/72 does not prove equivalent colour perception. One repeat produces 1–25 changed answers per model without a Holm-significant score shift; small valid-answer format changes may include such variation. Human perception, natural-image transfer, and a maximum frame-capacity threshold were not tested.

**Use of language-model assistance.** Codex generated analysis code and draft prose. Claude Sonnet 5.5 reviewed code, supplied aggregates, and a draft; Sonnet is also an evaluated model. That assistance is not an independent scientific endorsement. Numerical claims are checked against saved records with deterministic code; review suggestions are not used to grade model answers. Supplement F records the review's limited coverage.

## 6. Conclusion

Misleading labels frequently overturn answers that were correct on the same colour scene without labels. At gap 4, this redirects 41 of Sonnet's 70 correct answers and all 47 of Kimi's, compared with one of Opus's 72. The exploratory ladder shows that Opus also exhibits this behaviour as colour differences narrow. The measured distinction is when and how often an observed correct answer becomes text-directed.

## References

<ol class="refs"><li id="ref-1"><a href="https://arxiv.org/abs/2403.18406">W. Kim, C. Choi, W. Lee, and W. Rhee. An Image Grid Can Be Worth a Video: Zero-shot Video Question Answering Using a VLM. arXiv:2403.18406, 2024.</a></li><li id="ref-2"><a href="https://arxiv.org/abs/2504.04893v7">J. Westerhoff et al. SCAM: A Real-World Typographic Robustness Evaluation for Multimodal Foundation Models. arXiv:2504.04893v7, 2026 (initial version 2025).</a></li><li id="ref-3"><a href="https://arxiv.org/abs/2610.12650">N. Teker, R. Xiao, Z. Akata, and S. Wu. Feature Competition and Its Representational Origins in Vision–Language Models: Evidence from the Stroop Paradigm. arXiv:2610.12650, 2026.</a></li><li id="ref-4"><a href="https://doi.org/10.1007/BF02295996">Q. McNemar. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika 12(2):153–157, 1947.</a></li><li id="ref-5"><a href="https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf">S. Holm. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2):65–70, 1979.</a></li><li id="ref-6"><a href="https://doi.org/10.1177/1948550617697177">D. Lakens. Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. Social Psychological and Personality Science 8(4):355–362, 2017.</a></li><li id="ref-7"><a href="https://doi.org/10.1002/col.20070">G. Sharma, W. Wu, and E. N. Dalal. The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations. Color Research and Application 30(1):21–30, 2005.</a></li><li id="ref-8"><a href="https://www.jstor.org/stable/2276774">E. B. Wilson. Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association 22(158):209–212, 1927.</a></li><li id="ref-9"><a href="https://distill.pub/2021/multimodal-neurons/">G. Goh et al. Multimodal Neurons in Artificial Neural Networks. Distill, 2021. doi:10.23915/distill.00030.</a></li><li id="ref-10"><a href="https://platform.claude.com/docs/en/models/sonnet-5-5/overview">Anthropic. Claude Sonnet 5.5: Overview. Platform documentation, accessed 14 December 2026.</a></li></ol>

# Figure captions

Figure 1. Object-minus-integer changes on the original 150 cases. The red component counts gains and losses involving an invalid answer or cutoff; the teal component counts correctness changes among cases valid in both formats. The two components sum to the total score change. Valid-in-both cases are a diagnostic subset, not a replacement denominator.

Figure 2. Adding tile borders on 24 fresh right-edge scenes with frame labels. Each model sees the same scenes. Across the fixed eight-model panel, 43 responses change from wrong to correct and none change from correct to wrong. At the scene level, 14 improve and none worsen; 10 tie. The scene sign test is two-sided p = 0.000122. Qwen4-Max is excluded because no layout attempt completed.

Figure 3. Fresh misleading-label follow-up: 216 labelled scenes per completed model, with 72 at each CIEDE2000 gap (6, 4 and 3). Correct responses, choices of the box carrying the misleading target code, and other outcomes partition every response. Invalid answers and token cutoffs remain in the denominator. Uniform guessing would yield 24 correct on average. Qwen4-Max is excluded after two incomplete attempts; Haiku was not in this follow-up.

Figure 4. Adding misleading colour-code labels to the same 72 colour scenes at gap 4, with the same question and answer positions. The no-label condition still has box-number labels. Counts are recomputed from raw answers; all cutoffs count as wrong. This retrospective paired contrast isolates the effect of adding the labels as rendered, including text occlusion and semantic conflict; it does not isolate a cognitive mechanism.

Figure 5. Correct responses by hard-probe family. Four families contain 90 calls each and pure-white detection contains 72, for 432 per model. Colours encode percentages and cells show counts. Difficulty levels and repeated sequence IDs share structure, so the 432 calls are not 432 independent draws of all scene properties. These scores describe the tested mixture, not a universal model ranking.

Figure 6. Layout accuracy at 16, 25, 36, 49 and 64 frames. Each point contains 30 calls: three tasks and 10 scenes per task under one label/border setting. Lines only connect tested sizes. The plot does not establish a maximum readable frame count, and 30/30 does not establish population accuracy above 90%. Consult the task explorer to avoid hiding task-specific failures.

Figure 7. Decoded-answer changes between the selected original object-format run and one repeat on the same 150 cases, images, prompts, model IDs and saved request options. Changes range from 1 to 25 per model. Invalid or cut-off outputs decode to no answer. Two runs measure one observed disagreement rate, not a stable estimate of provider randomness or future reliability.

Figure 8. Correct no-label answers redirected to the misleading box at gap 4. Each model receives 72 pairs; the denominator beside each bar is its number of correct no-label answers. These conditional rates are retrospective descriptions of observed transitions, not estimates of latent visual ability.

Figure 9. Exploratory hard-set pairs, 18 scenes per gap. Lines count correct no-label answers. Stacked bars partition lure choices into those after correct and noncorrect plain answers. Opus also overrides previously correct answers at narrow gaps; the plot does not establish an exclusive fallback policy.

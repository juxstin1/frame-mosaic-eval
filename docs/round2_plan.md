# Round 2: what the matched-768 data shows, and the next test round

Status: proposal. Nothing in this document has been run against a model. The offline analysis is
`python -B -m analysis.round2_review` (writes `analysis/round2_review.json`); the round-2 runner is
`runner/round2.py`; its analysis is `analysis/round2_layout.py`. Paid runs wait for the owner's go-ahead.

## 1. What the 35 selected runs show

Scope: the 35 cells selected in `analysis/run_index.json` (17 models x integer and/or object
format, 150 calls each), plus the two verified thinking runs, kept separate. Every JSONL hash was
checked against the run index before reading.

### Statistical choices (fixed before looking at results)

- Estimand: accuracy over the fixed 150-case design. Cutoffs and invalid output stay in the
  denominator as wrong.
- Intervals: stratified group bootstrap, 4,000 resamples, seed 20261211. The resampling unit is
  the scene (task, n, seq), because the label-off and label-on calls reuse one scene; scenes are
  drawn within their (task, n) cell.
- Paired tests: exact two-sided McNemar on discordant pairs, Holm-corrected within each family
  (format effect across models, label effect across models).

### Findings

1. **The grader is sound for these tables.** An independent strict re-decode of all 5,250
   selected records matches the stored `correct` flag every time (0 mismatches). The known
   `eval/score.py` first-integer issue affects the older Gemma position logs only, not the
   matched-768 tables.

2. **Most models are within each other's error bars, and Opus is at the ceiling.** 95%
   intervals are about plus or minus 7 calls out of 150. Object format: Opus 5.5 147 [144, 150],
   Qwen4-Max 138 [131, 144], Kimi 137 [131, 143], Sonnet 5.5 135 [128, 142], Qwen3.5 130
   [123, 136], Haiku 5.5 124 [115, 132]. On the same calls, Opus is right where each of the others is wrong
   more often than the reverse (14 vs 2 against Sonnet, 12 vs 3 against Qwen4-Max; uncorrected
   p 0.004 to 0.035), but Qwen4-Max, Kimi, Sonnet and Qwen3.5 cannot be
   told apart (every pairwise p > 0.13). Opus alone scores 145 or more, so the current design
   cannot rank the top models.

3. **The integer-vs-object format gap is almost all output validity.** Large swings come from
   cutoffs at the 32-token cap (Kimi integer 150 cutoffs, Haiku integer 147, Mistral object 114,
   Qwen3-30B object 65, Gemma 4 26B integer 52, GLM-Flash 21 and 26). On calls valid in both
   formats, only Nemotron's gain survives Holm (10 gained, 0 lost, Holm p = 0.03).

4. **Frame labels help weak models a lot and top models not at all.** Gemma 12B object goes from
   35 to 64 of 75 with labels (29 gained, 0 lost); Opus 72 to 75, Kimi 69 vs 68, Sonnet 69 vs 66,
   Qwen4-Max 68 vs 70 (all Holm p = 1).

5. **A layout confound sits under many off-by-one misses (strong lead, not yet proof).** Tiles
   have no borders and the frame label sits in each tile's top-left corner, right next to the
   previous tile's right edge. When the answer object is in the right third of its own frame and
   labels are on, object-format models answer frame + 1 in 28% of moving_dot calls and 19% of
   tile_probe calls; with the object in the left third, 0% for both. Off-by-one is the most
   common error type overall (moving_dot 190, tile_probe 139), while column-major mix-ups are rare
   (3 and 19). The three items most models miss with one shared wrong answer all fit this
   pattern, for example moving_dot n=16 seq 3 with labels (truth 10; 13 of 17 models said 11, and
   the dot in frame 10 sits beside the "11" label). The caveat: only 5 moving_dot and 9
   tile_probe scenes have a right-edge object, and all models see the same scenes, so the 17
   models are not 17 independent tests.

6. **Count errors lean to overcounting** (259 over vs 100 under across object runs), most
   strongly at n = 4 and 9.

7. **The thinking bundle is large but bundled.** Cap 4096 + high effort + a new system prompt
   takes GLM-Flash from 123 to 140 and Nemotron from 93 to 138 (48 gained, 3 lost). The three
   changes are confounded, as HANDOFF.md already says.

### Where the data is too thin

- Five scenes per (task, n) cell is the binding limit. One scene moves a cell by 20 points, and
  scene content (like where the object sits) explains some cell-level oddities: pooled object
  accuracy on tile_probe is 0.61 at n = 36 but 0.74 at n = 64.
- Grid sizes jump from 16 to 36 to 64, so the drop-off point is coarse.
- Each model ran each case once at temperature 0, so run-to-run flip rate is unknown. Without it, a
  gap of a few calls between top models cannot be read as real.

## 2. The proposed round

### Arm A, layout (main arm): 600 calls per model

3 tasks x n in {16, 25, 36, 49, 64} x labels {off, on} x borders {off, on} x fresh scenes
seq 5-14 (10 per cell). Object format, cap 32, temperature 0, same prompts, same 768 x 768 resize.
Every scene is shown under all four label x border settings, so every contrast is paired.
Borders are the existing `Condition.borders` option in `mosaic/builder.py`; the prompt text does
not change.

Pre-registered hypotheses and tests (implemented in `analysis/round2_layout.py`):

- **H1, primary.** With labels on, borders reduce errors on right-edge items (object centre in the
  right third of its frame). Test: exact McNemar on scene-paired outcomes, pooled over models,
  plus a sign test over scenes that does not treat models as independent.
- **H2.** Labels still help once borders are on: per-model McNemar, Holm across models.
- **H3.** Accuracy by grid size at 16, 25, 36, 49, 64, per model and setting.
- **Borders overall.** Per-model McNemar, borders off vs on, within each label setting, Holm.

The fresh scenes include 24 right-edge scenes out of 100 position-task scenes (8 moving_dot,
16 tile_probe), so H1 has about 24 paired scenes per model and about 216 model-scene pairs across
the panel. If the effect is near the 19-28% seen above, that is enough for the pooled test; it is
not enough to call H1 for single models. Doubling seqs to 5-24 would double the cost.

### Arm B, replicate: 150 calls per model

The original 150 object cases, run again unchanged with the frozen runner, to measure how often
a temperature-0 answer flips between runs. This needs no new code:
`python -B -m runner.matched_768 --answer-object --models ... --out results/round2_replicate_v1`.

### Arm C, colour probes: 360 calls per model

Six four-box probes (2 x 2 grid, boxes numbered 1-4 above each box), one integer answer: the box
number. Drawn by `gen/probes.py`, run by `runner/probes.py`, analysed by `analysis/probes.py`.
Same frozen request code, object schema, cap 32, temperature 0 and system prompt as the other arms.

| Probe | Question | Decoys | Levels |
|---|---|---|---|
| hex_read | which box is labelled #FFFFFF | random codes, 3+ characters off | code printed 48 / 28 / 16 px |
| hex_one_char | which box is labelled #FFFFFF | one character off (#FFFFEF, #FFFF0F, #FFFFFE ...) | 48 / 28 / 16 px |
| white_box | which box is pure white | off-whites, unlabelled | CIEDE2000 20 / 10 / 5 |
| stroop | which box is pure white | the white_box scene with "#FFFFFF" printed on one off-white | 20 / 10 / 5 |
| ball_red | which box holds the red ball | 2-5 balls per box, orange and pink decoys | 20 / 10 / 5 |
| ball_hex | which box holds the #3A7BD5 ball | same crowds as ball_red, decoy blues | 20 / 10 / 5 |

"Three versions" is read as three difficulty levels per probe. For the hex-reading probes the
boxes share one fill, so Delta E does not apply and the level is the printed text size instead.
20 scenes per probe and level; the answer box is seq % 4 + 1, so each box is the answer 5 times.
Every decoy's measured CIEDE2000 (Sharma et al. 2005 formula, checked against their test pairs)
is within 0.25 of its level. Images are drawn directly at 768 x 768 with no resize, so box and
ball interiors are exactly their recorded colours. Stroop and white_box with the same level and
seq are the same image apart from the printed lure, so the Stroop effect is a paired contrast.

The scene list is committed as `proposals/round2/probes_cases.jsonl`; a live run regenerates all
360 images and stops on any drift. Estimate (`python -B -m runner.probes --estimate`, same token
means, prices and 25% margin as above): Opus 5.5 $2.09, Sonnet 5.5 $1.04, Kimi $0.93,
Qwen4-Max $0.49, HY4 $0.28, Qwen3.5 $0.16, Haiku 5.5 $0.05, Nemotron $0.05, Inkling2M $0.02;
**$5.11 total** for 3,240 calls.

```
python -B -m runner.probes --dry-run
python -B -m runner.probes --preview <folder>      # one PNG per probe and level, no calls
python -B -m runner.probes --models opus55 sonnet55 haiku55 kimi qwen4max qwen35 hy4 nemotron inkling2m --out results/round2_probes_v1
python -B -m analysis.probes results/round2_probes_v1
```

### Deferred: stress arm

Grids of 81 and 100 would be the way to separate Opus from the rest, but they need new entries in
`mosaic.builder.GRIDS`, which also changes `mosaic/make.py`'s budget table and the parametrized
geometry tests. It is left out of this PR so the change stays additive.

### Model panel

Opus 5.5, Sonnet 5.5, Haiku 5.5, Kimi, Qwen4-Max, Qwen3.5, HY4, Nemotron, Inkling2M; local Gemma
12B can join when its server is up (no API cost). Left out: Mistral, Qwen3-30B and GLM-Flash
(object runs mostly or partly cut off at cap 32), Scout and Gemini 3.7 Flash (weakest hosted
models).

### Cost (estimate, before any run)

From the measured mean object-format tokens per call in the matched-768 runs, times the provider
prices saved in `results/*/protocol.json` (hosted) and Anthropic list prices (Claude), plus 25%
margin (`python -B -m runner.round2 --estimate`):

| Model | Layout (600 calls) | Replicate (150 calls) |
|---|---|---|
| Opus 5.5 | $3.48 | $0.87 |
| Sonnet 5.5 | $1.74 | $0.44 |
| Kimi | $1.55 | $0.39 |
| Qwen4-Max | $0.82 | $0.21 |
| HY4 | $0.47 | $0.12 |
| Qwen3.5 | $0.26 | $0.06 |
| Haiku 5.5 | $0.09 | $0.02 |
| Nemotron | $0.08 | $0.02 |
| Inkling2M | $0.03 | $0.01 |
| **Total** | **$8.52** (5,400 calls) | **$2.14** (1,350 calls) |

About $10.70 for both arms.

## 3. How the runner stays faithful to the frozen protocol

`runner/round2.py` does not build its own requests. It points `runner.matched_768.run_model` at
the round-2 case list and, for the bordered half, at a `make_case` that only adds the border flag.
Tests in `tests/test_round2.py` check that:

- a borders-off case is byte-identical to `matched_768.make_case` (image, truth, prompt, condition);
- hosted and Claude request bodies are identical to the frozen runner's, except for the image
  when borders are on (requests are captured and stopped before leaving the machine);
- the 600 cases use only fresh seeds and each scene appears under all four settings;
- the committed case manifest `proposals/round2/layout_cases.jsonl` (truth, object position,
  image and prompt hashes per case) matches regenerated cases; the live runner rechecks all 600
  before its first call and stops on any drift;
- the layout analysis recovers a planted right-edge effect from a synthetic run.

Output goes to a new directory under `results/` with `bd0/` and `bd1/` subfolders, a
`protocol.json` that records both runner hashes and the manifest hash, and copies of both runner
sources. Records keep the matched-768 object protocol name, with borders in `condition`.

## 4. Running it (after a go-ahead)

Keys go in `~/.config/frame-mosaic-eval/.env` (on Windows, `C:\Users\<you>\.config\frame-mosaic-eval\.env`),
one per line:

```
DEEPINFRA_API_KEY=...
ANTHROPIC_API_KEY=...
```

Save the file as UTF-8. On Windows PowerShell 5.1, `>` and `Out-File` write UTF-16, which the
key reader cannot read; write it with `Set-Content` instead:

```
Set-Content -Encoding utf8 -Path "$HOME\.config\frame-mosaic-eval\.env" -Value "DEEPINFRA_API_KEY=...", "ANTHROPIC_API_KEY=..."
```

When that file exists, environment variables are ignored, so both keys belong in it. Install the
requirements first (`pip install -r requirements.txt`; the Claude models need `anthropic`). Before
any paid call, a live run rechecks all 600 images, reads the DeepInfra catalog and looks up each
Claude model, and stops if a model id is gone.

If a model stops on an error, the others finish both halves and the run exits 1 naming it. Rerun
just that model into a new folder and give the analysis both folders, oldest first:
`python -B -m runner.round2 --models <alias> --out results/round2_layout_v1b`, then
`python -B -m analysis.round2_layout results/round2_layout_v1 results/round2_layout_v1b`.
A rerun repeats all 600 of that model's calls, both halves, so it costs that model's full
estimate again: about $3.48 for Opus 5.5 (price table and measured tokens in
`runner.round2.estimate`, 25% margin included; `--estimate` prints it). The analysis merges the
folders only when their `protocol.json` files agree (case manifest, prompts, response format, output cap,
request code, and each model's id and options), so rerun from the same code and manifest.

```
python -B -m runner.round2 --dry-run
python -B -m runner.round2 --models opus55 sonnet55 haiku55 kimi qwen4max qwen35 hy4 nemotron inkling2m --out results/round2_layout_v1
python -B -m analysis.round2_layout results/round2_layout_v1
python -B -m runner.matched_768 --answer-object --models opus55 sonnet55 haiku55 kimi qwen4max qwen35 hy4 nemotron inkling2m --out results/round2_replicate_v1
```

Open items that stay with the owner: the `eval/score.py` bare-answer fix (offered earlier, not
made here), and whether to add the 81/100 stress grids.

## 5. What ran on 13 December 2026 (Claude models only)

The DeepInfra key was refused (HTTP 401 on every call, and on a free account lookup), so only
Opus 5.5, Sonnet 5.5 and Haiku 5.5 ran. The six DeepInfra models stay to run once a working key is
in place; each refused model left one error record and no answers. Console logs are in
`logs/round2_20261213/`.

Deviations, all recorded in each folder's `protocol.json`:

- **Pillow 11.0.0 for the layout and colour-probe arms.** The committed manifests were written under
  Pillow <= 11.0 (classic zlib); Pillow 12.2.0 (zlib-ng) on this machine compresses PNGs differently,
  so the PNG hashes differ and the pre-run check stops. Decoded pixels of all 960 images were checked
  identical across Pillow 10.4 to 12.2, so the models saw the same images either way. The replicate
  arm ran under Pillow 12.2.0, the version recorded by the original matched-768 runs.
- **Haiku colour probes rerun.** Haiku stopped at call 152 of 360 on an Anthropic timeout (no
  retries, by design). It was rerun whole into `results/round2_probes_v1b`; the analysis merges the
  folders (`python -B -m analysis.probes results/round2_probes_v1 results/round2_probes_v1b`).
- Claude takes no temperature (existing deviation), so "temperature 0" does not hold for Claude.

Results (raw counts; the planned layout analysis waits for the DeepInfra models):

| | Opus 5.5 | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|---|
| Layout, borders off (of 300) | 297 | 252 | 218 |
| Layout, borders on (of 300) | 299 | 273 | 249 |
| Colour probes (of 360) | 360 | 360 | 352 |
| Replicate: answers changed vs the original object run (of 150) | 1 | 4 | 23 |
| Replicate: correct, original / now | 147 / 148 | 135 / 137 | 124 / 117 |

The colour probes hit the ceiling: Haiku's only misses were ball_red at de05 (12/20); the printed
"#FFFFFF" lure was never picked. A design flaw found afterwards: in ball_red and ball_hex the target
is the only ball of its colour, and in about half the scenes the only one-off colour at all, so it can
be found as the odd one out (it does not explain Haiku's misses: 7/12 right with the shortcut, 5/8
without).

## 6. Arm D, hard colour probes

Because arm C was at ceiling, a harder arm was added: `gen/probes_hard.py`, `runner/probes_hard.py`,
`analysis/probes_hard.py`, `tests/test_probes_hard.py`. Nine boxes (chance 1 in 9); a random target
colour per scene given only as a hex code, drawn at random from a cloud of colours that are all at
least the level's gap apart (no extreme, central or one-off target); look-alike hex codes (8/B, 0/D,
E/F ...); every ladder run on past the expected breaking point. Five probes: hex_lookalike (text
12-5 px), fill_hex and fill_hex_stroop (gap 12 to 0.5; the stroop version labels every box with a
wrong code and one decoy with #T), ball_hex (gap 10 to 1, every ball a different colour) and
white_jnd (gap 3 to 0.5; 0.5 is the floor, since no 8-bit colour lies near a 0.3 gap from white).
Manifests hash decoded pixels, not PNG bytes, so they hold across Pillow builds.

- **Pilot** (`results/round2_hard_pilot_v1`, seeds 900-906, 4 scenes per level, Opus and Haiku,
  $0.45): set the main ladders (dropped px16 and de24, which both passed; added px05 and de005,
  because Opus was 4/4 at fill_hex de01). Flaw: the pilot's answers were only boxes 1, 3, 5 and 7.
  Pilot data are not pooled with the main run.
- **Main** (`results/round2_hard_v1`, seeds 0-17, 18 scenes per level, 432 calls per model, $3.02):

| Hardest steps (of 18; guessing gets about 2) | Opus 5.5 | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|---|
| hex_lookalike px06 / px05 | 8 / 8 | 6 / 8 | 1 / 1 |
| fill_hex de01 / de005 | 8 / 5 | 7 / 6 | 7 / 2 |
| fill_hex_stroop de03 / de01 | 10 / 0 | 3 / 0 | 0 / 0 |
| ball_hex de02 / de01 | 5 / 5 | 7 / 4 | 3 / 3 |
| white_jnd de005 | 4 | 5 | 2 |
| Total (of 432) | 295 | 281 | 196 |

Haiku picked the lure box in fill_hex_stroop on 15-18 of 18 scenes at every level from de12 down.
Opus 3 replies hit the 32-token cap (counted wrong). Paired McNemar over all 432 cases: Opus vs
Sonnet 37 vs 23 discordant, p = 0.09 (not separated); the only per-probe gap is fill_hex_stroop
(12 vs 2, p = 0.013 uncorrected, 0.065 after Holm over five probes). Sonnet vs Haiku 100 vs 15,
p < 0.0001. Two pilot readings did not hold at 18 scenes: Opus fill_hex de01 (4/4, now 8/18) and
Haiku hex px10 (1/4, now 12/18). Opus and Sonnet are still above chance at the hardest hex and
fill_hex steps, so those ladders can go further.

## 7. The six DeepInfra models, 13 December 2026 (evening)

With a new DeepInfra key, Kimi, Qwen4-Max, Qwen3.5, HY4, Nemotron and Inkling2M ran all four
arms, each into its own rerun folder that the analyses merge with the Claude folders (oldest
first). The four arms ran at the same time, so each model had up to four calls in flight; that
probably caused the HTTP 429 that stopped Qwen3.5's layout run. Reruns then went one at a time.

- **Qwen4-Max's layout run failed four times** and is left out of the layout analysis: 90 s
  timeout at call 65 (`round2_layout_v1b`), HTTP 429 at call 30 (`v1c`), HTTP 500 at call 227
  (`v1d`), plus the 13 December afternoon attempt refused with HTTP 401. Its probe, replicate and
  hard runs completed (hard after one timeout, rerun into `round2_hard_v1c`).
- The layout analysis has no model filter, so the eight-model summary
  (`results/round2_layout_v1/round2_layout_summary_8models.json`) was made by running it on copies
  of `round2_layout_v1`, `v1b` and `v1c` without the Qwen4-Max files. The nine-model summary next
  to it counts Qwen4-Max's missing answers as wrong and lists it under problems; do not read its
  pooled numbers.
- Spend for the day, from the saved token counts and prices: Claude $11.30, DeepInfra $6.55,
  total $17.86 (including failed partial runs and the pilot).

### Layout arm (8 models, 600 calls each, 150 per label x border cell)

**H1 holds.** With frame labels on, borders fixed right-edge items and broke none: pooled over the
8 models, 43 gained and 0 lost (exact McNemar p = 2e-13); over scenes, 14 better and 0 worse (sign
test p = 0.0001). Every model except Opus (already 24/24) improved on right-edge items.

| Model | Total of 600 | Labels off: borders off -> on | Labels on: borders off -> on | Right-edge, labels on (of 24) | Labels help once borders are on (Holm p) |
|---|---|---|---|---|---|
| Opus 5.5 | 596 | 147 -> 149 | 150 -> 150 | 24 -> 24 | 149 -> 150 (1) |
| Kimi | 545 | 127 -> 141 | 134 -> 143 | 18 -> 24 | 141 -> 143 (1) |
| Sonnet 5.5 | 525 | 119 -> 134 | 133 -> 139 | 20 -> 24 | 134 -> 139 (0.91) |
| Qwen3.5 | 523 | 116 -> 126 | 139 -> 142 | 20 -> 24 | 126 -> 142 (0.004) |
| HY4 | 498 | 114 -> 128 | 128 -> 128 | 19 -> 23 | 128 -> 128 (1) |
| Haiku 5.5 | 467 | 90 -> 105 | 128 -> 144 | 17 -> 24 | 105 -> 144 (2e-8) |
| Nemotron | 417 | 89 -> 88 | 111 -> 129 | 13 -> 24 | 88 -> 129 (2e-9) |
| Inkling2M | 382 | 69 -> 72 | 117 -> 124 | 16 -> 23 | 72 -> 124 (2e-10) |

Borders overall, Holm across models: significant for Kimi (both label settings) and for Haiku and
Nemotron with labels on. **H2:** labels still help a lot once borders are on for the weaker models
(Haiku, Nemotron, Inkling2M, Qwen3.5) and not at all for the top ones.

### Colour probes, arm C (9 models, of 360)

Opus 360, Sonnet 360, Qwen4-Max 355, Kimi 353, Haiku 352, Inkling2M 344, Nemotron 332, Qwen3.5 332,
HY4 326. The drops are almost all ball_red and ball_hex at de05; no model picked the "#FFFFFF" lure.

### Replicate (9 models, decoded answers that changed vs the selected original object run, of 150)

Opus 1, Kimi 1, Sonnet 4, Qwen3.5 5, Qwen4-Max 6, HY4 17, Haiku 23, Inkling2M 23, Nemotron 25. No
model's score change is significant (smallest McNemar p = 0.12, Haiku 124 -> 117). Model ids and
request options matched the original runs for all nine.

### Hard colour probes, arm D (9 models, of 432)

| Model | Total | hex_lookalike (90) | fill_hex (90) | fill_hex_stroop (90) | ball_hex (90) | white_jnd (72) | Stroop lure picked (of 90) |
|---|---|---|---|---|---|---|---|
| Opus 5.5 | 295 | 67 | 67 | 44 | 60 | 57 | 39 |
| Sonnet 5.5 | 281 | 67 | 66 | 34 | 57 | 57 | 56 |
| Haiku 5.5 | 196 | 36 | 62 | 3 | 41 | 54 | 85 |
| Kimi | 186 | 42 | 49 | 12 | 42 | 41 | 78 |
| Qwen4-Max | 168 | 30 | 39 | 8 | 41 | 50 | 81 |
| Inkling2M | 157 | 23 | 43 | 12 | 38 | 41 | 73 |
| Qwen3.5 | 132 | 23 | 46 | 1 | 26 | 36 | 89 |
| Nemotron | 119 | 13 | 42 | 0 | 25 | 39 | 90 |
| HY4 | 115 | 23 | 32 | 2 | 28 | 30 | 86 |

Adjacent models in this ranking, exact McNemar over all 432 cases with Holm over the 8 pairs: only
Sonnet vs Haiku is separated (100 vs 15, Holm p = 1e-15). The scores fall into three groups (Opus
and Sonnet; Haiku, Kimi, Qwen4-Max and Inkling2M; Qwen3.5, Nemotron and HY4), but neighbours within
and across groups are not separated by this test. Every model except Opus and Sonnet picks the
lying label on 73-90 of 90 stroop scenes. Weaker models fall back on a favourite box when unsure
(Kimi answered box 5 on 105 of 432 calls, Nemotron 101, HY4 box 8 on 91; each box is the truth 48
times).

## 8. Follow-up: does Opus resist lying labels better than Sonnet? (fixed before running)

In the main hard run, Opus 5.5 was right on 12 fill_hex_stroop scenes where Sonnet 5.5 was wrong,
and the reverse happened twice (p = 0.013 uncorrected, 0.065 after Holm over five probes). That was
found by looking, so it needs fresh data before it counts.

- **Stage `confirm`** of the hard arm (`python -B -m runner.probes_hard --stage confirm --models
  opus55 sonnet55 --out results/round2_hard_confirm_v1`): fill_hex_stroop at gaps 6, 4 and 3 (the
  range where the two differed; both were 18/18 at 12 and 0/18 at 1 and below), plus the unlabelled
  fill_hex at gap 4 as a check. 72 fresh scenes per level (seeds 100-171, each box the answer 8
  times), 288 calls per model, manifest `proposals/round2/probes_hard_confirm_cases.jsonl`.
  Estimate $2.51.
- **The one confirmatory test:** exact two-sided McNemar, Opus vs Sonnet, on the 216
  fill_hex_stroop scenes pooled over the three gaps; alpha 0.05, no correction (one test).
- **The check:** if the two also differ on the unlabelled fill_hex at gap 4, a stroop gap could be
  colour perception rather than resistance to the label, and will be reported that way.

### 8.1 Result (13 December 2026, evening)

Both runs completed, 288 of 288 calls each, no errors. Cost $1.97 (Opus $1.32, Sonnet $0.65).

| | Lying labels, gap 6 | gap 4 | gap 3 | All 216 | Picked the lying box | No labels, gap 4 (check) |
|---|---|---|---|---|---|---|
| Opus 5.5 | 68/72 | 62/72 | 46/72 | **176** | 15 | 72/72 |
| Sonnet 5.5 | 56/72 | 27/72 | 10/72 | **93** | 120 | 70/72 |

- **Confirmatory test:** Opus right where Sonnet was wrong on 89 scenes, the reverse on 6;
  exact two-sided McNemar p = 5e-20. Confirmed.
- **Check:** on the unlabelled scenes at gap 4 they differ on 2 scenes (2 vs 0, p = 0.50), so the
  gap is about resisting the label, not about seeing the colours.
- Opus hit the 32-token cap on 12 lying-label calls (6 at gap 3, 4 at gap 4, 2 at gap 6), empty
  answers counted wrong; Sonnet on none. This can only work against Opus.
- Results page: `docs/round2_results.html`, built by `python -B -m analysis.round2_page`.

### 8.2 The same follow-up on the six DeepInfra models (fixed before running)

In the main hard run every DeepInfra model picked the lying box on 73 to 90 of 90 lying-label
scenes. Question: can any of them ignore the label at all?

- Same stage, same 288 scenes, same protocol (`--stage confirm --models kimi qwen4max qwen35 hy4
  nemotron inkling2m --out results/round2_hard_confirm_v1b`), merged with `_v1` by the analysis.
  Estimate $1.54. A model whose run stops is rerun once into a new folder, then left out.
- **Confirmatory, per model:** one-sided exact binomial test that its lying-label score over the 216
  scenes is above chance (1 in 9), Holm's correction over the six models. A model "resists the label
  at all" only if its corrected p is below 0.05.
- **Reported, not tested:** how often each picked the lying box, the no-label check at gap 4 (a model
  that also fails there cannot see the colours, so its lying-label score says little about the label),
  and paired McNemar against Sonnet 5.5's 93/216.

### 8.3 Result for the DeepInfra models (13 December 2026, night)

Five of six completed, 288 of 288 calls each, no errors. Qwen4-Max timed out twice (after 56 answers
in `_v1b`, then after 10 in the rerun `_v1c`) and is left out as planned
(`python -B -m analysis.probes_hard results/round2_hard_confirm_v1 results/round2_hard_confirm_v1b
results/round2_hard_confirm_v1c --exclude qwen4max`). Cost $0.97.

| | Lying labels, all 216 | Picked the lying box | No labels, gap 4 (check, of 72) | Above chance, Holm p |
|---|---|---|---|---|
| Inkling-2-Mini | 19 | 183 | 39 | 1.00 |
| Kimi-K3.1-Pro | 2 | 214 | 47 | 1.00 |
| Nemotron-3.5 | 1 | 212 | 26 | 1.00 |
| Qwen3.5-397B | 0 | 214 | 33 | 1.00 |
| Hy4 | 0 | 215 | 34 | 1.00 |

- **Confirmatory:** none of the five is above chance (24 of 216). None of them resists the label at all.
- **Check:** without labels all five find the colour well above chance (26 to 47 of 72, chance 8), so
  they can see the colours; with a label in the picture they go with the printed code instead.
- Against Sonnet 5.5's 93/216 every one of them is far behind (paired McNemar p from 4e-16 to 2e-28).

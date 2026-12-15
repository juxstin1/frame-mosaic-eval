# Focused controls for the label-override result

Status: proposed on 14 December 2026, after inspecting the existing results. No new benchmark
calls have been made. This document specifies an extension, not an externally registered protocol.
The scene IDs are already studied; new responses on them are controls on that scene set, not an
independent sample of unseen scenes.

The current paper can report observed correct-to-lure transitions. The extension should test
whether those transitions depend on conflicting codes, thinking configuration, and the response cap.
Truthful overlays alone cannot distinguish colour use from text use because both cues agree.

## Exact call counts

| Arm | Minimum addition using saved reference calls | Calls | Recommended contemporaneous design | Calls |
|---|---|---:|---|---:|
| Overlay controls, Opus / Sonnet / Kimi | 72 gap-4 scenes × truthful and neutral overlays × 3 models | 432 | Four overlays, including rerun plain and misleading, × 72 × 3 | 864 |
| Sonnet configuration sensitivity | Plain and misleading gap 4 × 72, adaptive thinking with low effort | 144 | Same; its current configuration is rerun in the overlay arm | 144 |
| Integer cap sensitivity, Kimi / Sonnet / Haiku | Original 150 cases × 3 models at cap 256 | 450 | Both caps 32 and 256 × 150 × 3 | 900 |
| Haiku follow-up | Original 288-case follow-up: labelled gaps 6, 4, 3 plus plain gap 4 | 288 | Those 288 plus truthful/neutral gap 4: another 144 | 432 |
| Opus colour cap sensitivity | Plain and misleading gap 4 × 72 at cap 256 | 144 | Same; cap-32 reference is rerun in the overlay arm | 144 |
| **Total planned completed calls** | | **1,458** | | **2,484** |

The 1,458-call version closely matches the proposed roughly 1,500-call budget and explicitly
tests Opus's four gap-4 cutoff losses. It compares several new conditions with older runs.
I recommend 2,484 if the goal is a cleaner revision: it repeats reference conditions in the
same collection window, includes Haiku in the new overlay controls, and reruns both integer caps.
Neither count includes retries. The larger version is 1,026 more completed calls, not another
broad model sweep. Dollar cost must be quoted from current provider prices and recorded token
usage before launch; no live price quote is implied here.

## 1. Overlay intervention

Use sequence IDs 100–171 at nominal CIEDE2000 gap 4 from
`proposals/round2/probes_hard_confirm_cases.jsonl`. Keep all fills, box coordinates, box numbers,
target code, question, system text, schema, saved model options, and cap 32 fixed.

Four renderings of each scene:

- **Plain:** existing no-colour-code scene, with box numbers retained.
- **Misleading:** existing derangement of the nine fill codes; one wrong box displays the target.
- **Truthful:** each box displays its own fill's RGB hex code. This uses exactly the same code
  vocabulary as the misleading scene, reassigned to the correct boxes.
- **Neutral strings:** keep `#` and map the six hexadecimal characters of each misleading label
  one-to-one from `0123456789ABCDEF` to `GHIJKLMNOPQRSTUV`. Strings have the same length and
  repetition structure but cannot be valid RGB codes or equal the target code.

Use the existing 20-pixel font, anchors, and per-box text colour in all text arms. Preserve pixels
outside the union of text regions. Record each text bounding box and foreground-pixel count:
matching layout and character count does not make distinct glyphs pixel-identical. Do not change
the font only in the new arms. Match regenerated plain/misleading images to the saved decoded-RGB
hashes before any request.

Primary contrast: misleading minus neutral accuracy, paired within scene, separately for each
included model; exact two-sided McNemar with Holm across the declared panel (3 in the minimum
design, 4 in the recommended design). Report paired scene-bootstrap intervals and all four raw
accuracies. The scenes are reused, so this is a prospectively specified extension analysis on an
already studied design, not a new scene-level replication.

Report correct-to-lure transitions using plain successes as the conditional denominator, alongside
full-denominator scores. Secondary: truthful-minus-neutral, neutral-minus-plain, and
misleading-minus-plain contrasts. Do not claim cue selection from truthful accuracy alone. All
errors, invalid responses, and cutoffs remain in the denominator; no conditional filtering becomes
the primary accuracy score.

Acceptance: complete coverage, eight truths per box per condition, identical non-treatment
inputs, exactly one target-code lure in each misleading image, truthful codes matching every fill,
and no neutral string matching any valid RGB code. A null contrast is a reportable outcome.

## 2. Sonnet settings

The saved Sonnet condition is `thinking: {type: "between_tools"}`, with effort omitted. This is
the provider's mode without up-front thinking, and the benchmark sends no tools. The proposed
second condition explicitly requests `thinking: {type: "adaptive"}` and
`output_config: {effort: "low"}` while retaining cap 32 and every other field.
That matches the named adaptive/low regime used by Opus more closely; it does not guarantee equal
compute. It changes a configuration bundle, so attribute the contrast to that bundle.

The alternative is leaving `between_tools` in place and setting effort low; that isolates the
effort field but does not match Opus's adaptive mode. Choose adaptive/low for the requested
cross-configuration sensitivity check, and record its extra thinking-token cost and cutoff rate.
Before launch, verify both model capabilities and the outgoing request bodies; never silently
substitute another setting after a rejection. Current references:
[thinking configuration](https://platform.claude.com/docs/en/build-with-claude/thinking) and
[Sonnet overview](https://platform.claude.com/docs/en/models/sonnet-5-5/overview), checked 2026-12-14.

Primary estimate: within-Sonnet difference in the gap-4 label penalty between its saved regime
and adaptive/low, bootstrapping the 72 paired scenes. Retain Opus as a separately configured
reference. If cap-induced failures obscure this comparison, report that fact; do not adapt the
cap after seeing scores and call the result a single-variable reasoning experiment.

## 3. Cap interventions

For the integer study, use all original 150 cases for each of Kimi, Sonnet, and Haiku from the
selected run index, not just cases that failed. Only the cap changes: 32 versus 256. Keep the
bare-integer schema, integer-only prose, image hashes, model options, and grading rule.
Report transitions among correct / valid wrong / invalid / cutoff; retain all raw text and usage.
The minimum version compares cap 256 with archived cap 32. The recommended version interleaves
both caps so provider/time variation is less confounded with the intervention.

This tests recovery under a larger integer-response budget. It does not isolate a general
format × cap interaction: that would also require both object-format caps under the same window.
Repeated digits may continue to cap 256, so 450 new calls are not guaranteed to cure the failures.

For Opus colour probes, rerun all 144 plain/misleading gap-4 calls at cap 256, not just its four
cutoffs. Compare with the 144 cap-32 calls in the overlay arm. This directly tests whether its
label penalty changes with the response budget. Analyse both accuracy and correct-to-lure
transitions; extra tokens may change answers as well as remove cutoffs.

## 4. Haiku coverage

Run Haiku's complete original follow-up (288 calls), using its saved disabled-thinking setting.
The recommended package also gives it truthful and neutral gap-4 overlays, making 432 calls.
Report it as a newly added family member selected after its hard-set behaviour was observed.
Do not retroactively insert it into the original Opus–Sonnet primary hypothesis or the six-model
DeepInfra family. Its inclusion improves family coverage; it does not make every possible Claude
configuration represented.

## Collection and analysis rules

- Freeze the manifest, protocol text, model IDs/options, analysis families, and request-order seed
  before collecting responses. Use independent, single-turn requests without conversational
  history. Interleave condition order within a scene and save that order.
- Log transport failures separately from completed model outputs. A cutoff is a completed output
  and is never retried because it scored poorly. Permit at most one identical retry of a transport
  failure; keep both records and select the first successful transport response independent of
  its correctness. The call totals above exclude those attempts; stop at a separately agreed
  retry/spend ceiling rather than silently increasing the budget.
- Save complete request configuration, timestamps, response model ID, raw text, stop reason,
  usage counters, response/case hashes, and endpoint errors. Regrade by strict decoding, not a
  language-model judge. Missing usage counters remain unknown.
- Analyse any incomplete block with its exact coverage disclosed. Do not invent responses,
  concatenate unrelated partial sweeps, or adapt exclusions based on answer quality.
- Report every declared contrast, including null results. Put exploratory warning-prompt or
  additional-budget analyses in a separate family.

## What these controls still leave open

Truthful/neutral images improve the interpretation of overlays, but do not by themselves settle
whether following a printed code is a sensible prior. An explicit warning arm would test that
more directly: the same misleading images with the added sentence, “Printed colour codes may be
incorrect. Choose by the box fill and ignore codes printed inside the boxes.” This costs 216
extra calls for Opus/Sonnet/Kimi, or 288 with Haiku, and is outside both totals above. It is a
prompt intervention, not a substitute for the unchanged-prompt controls.

Likewise, a second plain observation would test stability of each “previously correct” case;
one plain success is not a direct measurement of internal certainty. New unseen scene IDs would
be needed for a further scene-level replication. These are optional extensions, not prerequisites
for reporting the existing paired transitions.

## Owner, artifacts, and next action

Codex owns the offline generator/runner changes and deterministic tests. The author selects the
1,458- or 2,484-call scope and its live spending ceiling before paid inference. Required inputs
already exist locally: both scene manifests, the selected original run index, and saved options.

The next implementation artifacts are a new versioned control renderer, request-capture tests,
and a frozen manifest under a new proposal directory; historical runners/manifests remain the
reference. Acceptance is the input and coverage validation above plus captured requests proving
that only the designated treatment fields differ. The current runner has no truthful/neutral
arm, so there is **no ready launch command yet**. Implementing those adapters and obtaining a
current cost estimate are unfinished work. No blocker prevents the present manuscript revision.

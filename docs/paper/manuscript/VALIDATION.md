# Manuscript validation — 14 December 2026

The deliverables are an eight-page manuscript and six-page supplement, each in HTML, PDF,
and expanded Markdown. Edit the two `.template.md` files and run
`python -B -m analysis.paper_manuscript` to regenerate them.

## Evidence and rendering

- The refreshed evidence calculation regrades 20,544 selected responses. All 225 recorded
  source hashes still match, and four historical summaries still reconcile.
- `claims.json` contains 86 numerical, table, and example entries and the evidence-file hash.
- **22 targeted tests passed** across `tests/test_manuscript.py` and `tests/test_paper.py`.
  They cover stale inputs, saved-answer diagnostics, grouped comparisons, substitutions,
  local links, references, and PDF pagination.
- Both manuscript documents have the expected page count, no blank or overflow pages,
  no browser errors, loaded figures, and no desktop/mobile viewport overflow.
- The three evidence pages also passed browser checks, including the model/task explorer,
  caption button, image loads, mobile widths, and print export.
- Final PDF pages were rendered and visually inspected, including the abstract, methods,
  references, figures, and dense supplement tables. The cap-diagnostic table initially
  pushed its caption onto an extra page; row spacing was corrected and pagination retested.
- The earlier full-suite result of 1,001 passes in `../VALIDATION.md` predates the manuscript
  and override-revision tests. It used isolated Pillow 11.0.0 for historical PNG-byte checks.
  The 22-test manuscript pass used installed Pillow 12.2.0. For final branch consolidation,
  the full `tests` directory plus the seven relocated-config draft tests passed under isolated
  Pillow 11.0.0: **1,021 tests and 9 subtests**. The evidence pages and both
  PDFs were regenerated under that historical renderer before the full-suite run.

`requirements-paper.txt` records the tested document/browser dependencies and historical
Pillow pin. The two-line relocated-draft root fix was included in this consolidation; its
seven tests run with `MATCHED_RUNNER_CANDIDATE` pointing to the draft. The frozen experimental
runners, inputs, and saved responses retain their recorded hashes.

Final Git-blob verification found checkout-dependent CRLF bytes in the run index and four
case manifests, plus a manuscript template. The existing input files were restored to their
unchanged committed LF bytes, paper text writers now emit LF explicitly, and `.gitattributes`
preserves that convention. The derived audit and template hashes were refreshed accordingly.
No response data or committed manifest content changed. All 225 input hashes, the evidence
JSON hash, and template hashes were checked against the staged Git bytes before consolidation.

## Model-assisted review and disposition

Claude Code, through the Max-only `claude-worker` skill, reviewed the prose, supplement,
claim ledger, and the first portion of the evidence JSON. It found no arithmetic errors
in what it read. It did not reproduce the raw-data analysis or read every evidence section.
Codex verified and integrated the relevant findings:

- Scoped Opus–Sonnet claims to the saved configurations and labelled cases; marked the
  gap-4 penalty/interaction analyses retrospective. The no-label arm itself was planned.
- Led with the grouped confidence interval and added a retrospective sequence-level sign
  test: 58 IDs favour Opus, 3 favour Sonnet, and 11 tie; two-sided p = 3.286e-14.
  The original call-level McNemar result remains explicitly labelled as planned.
- Clarified that gap-specific generators draw different colours despite shared sequence
  IDs and answer positions. Shared IDs are not proof of identical scene content.
- Added full-set border gains and losses beside the targeted subset, plus the limited
  evidence for borders when frame labels are absent.
- Added provider-usage and output-text checks for cap failures. The review's suggestion
  of hidden reasoning was not adopted: the largest integer failures are predominantly
  digit strings, with zero reasoning/thinking tokens reported. Missing counters elsewhere
  remain missing, not zero.
- Confirmed that the layout scene sign test was in the original plan, rather than
  relabelling it retrospective. The DeepInfra extension followed the recorded Opus–Sonnet
  result and preceded its own runs; this chronology is now explicit.
- Stated completion-based exclusions, the limits of the selected panel, and the absence
  of a recorded further rationale for Haiku's omission from follow-up.
- Added earlier CLIP typographic-attack work, checked the recent Stroop citation against
  its primary arXiv page, and retained all nine references with source links.

Sonnet is also an evaluated model. Its review is editorial/code assistance, not independent
scientific validation. The initial nine-reference draft has since gained a tenth source for
Sonnet's documented thinking configuration. Codex performed the later override revision
without another Claude review; strict decoding and saved truth remain the score authority.

## Revision after the override/fallback critique

- The abstract and Results now lead with correct-to-lure transitions. Colour results appear
  before format and layout, and most interpretation limits sit in the Discussion.
- New derived tables partition every paired hard-set and gap-4 lure choice by the outcome
  of its plain counterpart, checking all fills, targets, truths, and prompt hashes. They
  reconcile to every corresponding historical aggregate. `label_transitions.csv` exports
  45 hard model–level rows and seven follow-up rows.
- Verified gap-4 conditional counts: Sonnet 41/70, Kimi 47/47, Opus 1/72. At hard gap 3,
  Sonnet has 14 overrides and one lure after a plain failure, rather than 15 overrides.
- Verified the boundary of the proposed fallback claim: Opus overrides six of eight plain
  successes at gap 1 and all five at gap 0.5. Its 39 hard-set lure choices partition into
  17 after plain success and 22 after plain failure. Haiku has 58 overrides among 62 plain
  successes; its 85 total lure choices are not 85 overrides.
- Two new standalone SVG/PNG/PDF figures display the conditional gap-4 result and hard-set
  partitions. The manuscript still has eight pages and the supplement six.
- Disclosed Sonnet's reviewing role in both manuscript and supplement. The provider's
  `between_tools` documentation describes no up-front thinking; that setting is no longer
  described as if it necessarily supplies extra deliberation in these tool-free calls.
- `CONTROL_PLAN.md` specifies 1,458 minimum or 2,484 contemporaneous completed calls,
  including Opus cap sensitivity, exact neutral strings, retries, analysis families, and
  remaining implementation work. It makes no claim that truthful overlays alone settle
  cue use or the prior-reliability explanation. No control results are fabricated.

These checks establish consistency of the saved evidence and generated artifacts, not
publication acceptance or a mechanism for the observed errors. Author details, attribution,
venue formatting, and the final novelty argument remain author decisions. No new benchmark
inference or manuscript submission was performed. Repository commits and the default-branch
merge are a separately authorized consolidation of this completed draft and its evidence.

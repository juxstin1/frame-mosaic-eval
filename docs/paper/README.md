# Paper evidence pages

Open `index.html` locally. The pages work without a server or external assets.

- `index.html`: synthesis, claim scope, draft abstract.
- `evidence.html`: full tables, paired control, example stimuli, frame-size explorer.
- `methods.html`: statistics, audit, limitations, model options, related work.
- `figures/`: nine figure sets in SVG, PDF and PNG, plus two verified example PNGs.
- `data.json`: all derived statistics and repository-relative input SHA-256 values.
- `confirm.csv`, `formats.csv`, `repeat.csv`, `label_transitions.csv`: reusable tables.
- `captions.md`: original captions for the figures.
- `manuscript/`: eight-page manuscript, six-page supplement, editable templates, and BibTeX.

Build the manuscript with `python -B -m analysis.paper_manuscript` after building these pages.

Regenerate from the repository root: `python -B -m analysis.paper_site`.
Validate: `python -B -m pytest -p no:cacheprovider tests/test_paper.py -q`.
Use `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` for the repository's isolated test collection.

Historical image-byte tests in `tests/test_probes.py` and `tests/test_round2.py`
require Pillow 11.0.0 (the original PNG encoder). Pillow 12.2 changes encoded PNG
hashes even when decoded pixels agree; this is documented in `docs/round2_plan.md`.
The new paper analysis and its tests work with Pillow 12.2.0.

The report reads frozen results. It makes no model calls, needs no keys, and does not
modify historical logs, manifests or summaries. The baseline and fresh arms retain
their own denominators. A response count is not an independent-scene count.

Generated on 2026-12-14. All newly added contrasts and intervals are retrospective.
The existing tests specified before the follow-up remain labelled separately.
Publication and scientific framing still require the author's review.

# Manuscript draft

- **Read:** `manuscript.html` or `manuscript.pdf` (eight pages).
- **Supplement:** `supplement.html` or `supplement.pdf` (six pages).
- **Editable prose:** `manuscript.template.md` and `supplement.template.md`.
- **Expanded Markdown:** `manuscript.md` and `supplement.md`.
- **References:** `references.bib` and `references.json`; ten sources checked on 2026-12-14.
- **Numerical provenance:** `claims.json` links substitutions and tables to `../data.json`
  and records its SHA-256. Each build rechecks all 225 recorded evidence-source hashes.
- **Build checks:** `build-report.json` records pagination, blank pages, browser errors,
  and desktop/mobile overflow. It is a rendering report, not scientific acceptance.
- **Review and validation:** `VALIDATION.md` records checks and model-assisted review,
  including the disclosure that Sonnet is also a test subject.
- **Focused controls:** `CONTROL_PLAN.md` specifies the 1,458-call minimum and 2,484-call
  contemporaneous design. These are proposed; the variant runner is not yet implemented.

From the repository root:

```powershell
python -m pip install -r requirements-paper.txt
python -m playwright install chromium
python -B -m analysis.paper_site
python -B -m analysis.paper_manuscript
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B -m pytest -p no:cacheprovider tests/test_manuscript.py tests/test_paper.py -q
```

Dependency/browser installation needs network access; the subsequent default build generates
Markdown, HTML, and PDFs without benchmark inference or network requests. `--no-pdf` updates
only text and HTML; PDFs then require a subsequent default build.
If the saved evidence has changed, regenerate it with `python -B -m analysis.paper_site` first.
Editing a generated Markdown or HTML file will be overwritten; edit the templates instead.

This draft uses installed Python-Markdown 3.10.2 (BSD-3-Clause) and Playwright 1.64.1
(Apache-2.0) with local Chromium for PDF layout. Rendering runs locally without a service
fee. The installed alternative, ReportLab 4.5.1 (BSD), also renders locally but would require
a separate document-layout implementation. Markdown plus Chromium was chosen so one editable
source produces both browser and print views. The ordinary report uses existing NumPy and
Matplotlib; no model weights or model keys are needed to rebuild the manuscript.

Author names, affiliations, acknowledgments, and submission venue are intentionally pending.
The draft is not submitted, peer-reviewed, or a claim of priority over the cited work.
The closest typographic/Stroop studies are discussed directly. A final novelty review and
author approval remain publication work; they do not block editing this manuscript.

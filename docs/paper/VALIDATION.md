# Validation on 14 December 2026

The paper pages were generated with `python -B -m analysis.paper_site`.

- 20,544 selected responses independently regraded from their saved raw text and finish reason.
- All 225 recorded input hashes still matched after the build.
- Four existing round-2 numerical summaries reconciled to the fresh calculations.
- The two example stimulus images matched their saved decoded-RGB pixel hashes.
- Nine new paper tests passed under the installed Pillow 12.2.0.
- The full repository suite passed: **1,001 tests**, using an isolated Pillow 11.0.0 package
  for the historical PNG-byte manifest tests (31.06 seconds).
- The same suite under Pillow 12.2.0 had 999 passes and two historical PNG-byte manifest
  failures. This encoding-version difference is already documented in `docs/round2_plan.md`.
  Neither saved manifests nor historical result files were changed to make the tests pass.
- Chromium checked all three HTML pages at desktop and 390-pixel mobile widths: no page
  errors, no viewport overflow, every figure loaded, and every local link target existed.
- The model/task/presentation explorer was checked against its exported data, and the
  caption-copy button was exercised. A print PDF was generated as a local review artifact.
- The generated text artifacts were checked for machine paths and obvious key assignments.

A separate Claude Code review (Sonnet 5.5 through the Max-only worker) checked the new
analysis/report code and supplied aggregates. It did not independently run the raw-data
analysis. Its review led to explicit answer-position checks, a breakdown of label losses
into lure / other wrong / cutoff, boundary-interval notes, and the full-scene border totals
beside the targeted subset. Codex integrated and tested those changes.

Sonnet 5.5 is also an evaluated model. Its review is code/editorial assistance, not an independent
scientific endorsement. Correctness uses deterministic decoding and saved ground truth, not a
model judge. The later manuscript revision is documented in `manuscript/VALIDATION.md`.

To repeat the complete historical-renderer suite without changing the installed Pillow:

```powershell
uv --cache-dir build/paper-uv-cache pip install --python python --target build/paper-pillow11 --no-deps --index-url https://pypi.org/simple Pillow==11.0.0
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B -c "import sys; sys.path.insert(0,'build/paper-pillow11'); import pytest; sys.exit(pytest.main(['-p','no:cacheprovider','tests','-q']))"
```

The isolated package and download cache used for this validation were removed afterward.
No benchmark inference was run during this validation.
These checks establish arithmetic, artifact, and browser behavior. They do not establish
scientific novelty, venue acceptance, hidden provider behavior, or an internal mechanism.

## Final branch-consolidation check

After the manuscript and override revision, the evidence pages and both PDFs were rebuilt
under isolated Pillow 11.0.0. The complete `tests` directory plus the seven relocated-config
draft tests passed: **1,021 tests and 9 subtests**. All 225 recorded source
hashes match the canonical Git bytes. `requirements-paper.txt` declares the tested paper-build stack.
The 22 paper/manuscript tests also passed separately under installed Pillow 12.2.0.
Paper text and hashed text inputs now use explicit LF line endings to prevent checkout-dependent
audit failures. The existing run-index and case-manifest Git blobs were not changed.

# Integration verification

## Changes
- Supplied field project: 2,200 records / 22 labels; original notebook used an absolute macOS CSV path; serving pickles were trained with scikit-learn 1.7.2. The ZIP contained a JavaScript API helper but no HTML page.
- Supplied garden project: 77 plants / 53 fields; saved pipeline and support artifacts target scikit-learn 1.8.0. SHA-256 of the untouched master catalogue matches metadata. Removed redundant notebook-local artifacts and caches from distribution.
- Added one FastAPI application, two independent API namespaces, landing page, field-crop page, shared navigation, and combined Swagger. Original garden recommendation logic is preserved. Field API retains model selection and response keys, and the legacy `/predict` alias.
- Regenerated GaussianNB and RandomForestClassifier(n_estimators=20, random_state=0) on the supplied CSV using the original stratified split (random_state=2). Both pass prediction and probability comparisons after serialization. Field holdout accuracy: NB 1.0, RF 0.997727; holdout macro F1: NB 1.0, RF 0.997726. These are dataset split results, not field validation.
- Updated Windows training/start scripts; retained the previously Windows-tested dependency pins and setup script from the garden archive. Historical field notebook has portable data lookup; deployment notebook calls the field training module. Historical field pickles omitted because they are incompatible/unused.

## Tests actually performed
Linux, Python 3.13.5, scikit-learn 1.8.0, pandas 2.2.3, numpy 2.3.5, FastAPI 0.128.2 (not the full pinned Windows environment).
- `python -m pytest tests -q`: 18 passed (12 existing garden tests, 6 integration cases).
- Uvicorn started; actual HTTP requests to landing page, both module HTML pages, Swagger, OpenAPI, CSS, JS, plant search all returned 200.
- Concurrent live HTTP POSTs to field prediction and garden recommendation both returned 200. Field example returned rice, garden default profile returned 12 eligible conditional candidates.
- Invalid field humidity, invalid model choice and invalid garden geometry covered by integration tests.
- Attempted Chromium browser automation, but navigating to localhost failed with ERR_BLOCKED_BY_ADMINISTRATOR. Visual layout and actual browser interactions were not verified in this environment.

## Remaining limits
- Fresh Windows installation, integrated PowerShell execution and complete notebook rerun were not performed in this Linux environment. Original garden notebooks and results are retained from the submitted, Windows-verified archive. Rebuild both models with `train.ps1` before first use on a new machine.
- No public tunnel was opened; no external credentials included.
- Single process concurrent requests, not isolated processes or guaranteed CPU parallelism. No real-world validation of either system; garden labels are synthetic and catalogue confidence low.

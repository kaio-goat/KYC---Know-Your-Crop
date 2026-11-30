# KYC | Know Your Crop — Home Garden V3

**Notebook-first ML research prototype** · Hyderabad-first · Python, scikit-learn, pickle, FastAPI.

This is a standalone rebuild of the Home Garden module. It retains the original 77-record, 53-column plant catalogue but replaces V2's heuristic ranking with a trained binary suitability ranking pipeline plus explicit feasibility/safety checks. It does not modify the existing KYC field-crop repository.

## Before you begin

- Use 64-bit Python **3.14.6** and rebuild the virtual environment on each Windows laptop. Only load locally trained, trusted pickles.
- The catalogue is a **knowledge base**, not labelled cultivation observations. All 77 records have low confidence; many numerical requirements are estimates. The 123-record/64-field CSV mentioned in a separate research report was not available in this session; do not confuse the two versions. No need to delay the academic prototype, but obtain independent outcomes and horticulturist-reviewed thresholds before asserting real-world accuracy or safety.
- This module covers containers in indoor, balcony and terrace settings; it does not replace the original field-crop classifier using N/P/K, humidity and rainfall. It has no live weather, authenticated production service or verified structural-load assessment. SHAP is not included; permutation importance and signed rule margins are implemented instead.

## 1. Create your local development environment

Open PowerShell in the project root and run these scripts in order.

```powershell
.\setup.ps1
.\train.ps1
.\start.ps1
```

Setup creates or reuses the local environment, installs pinned packages using wheels, and registers its kernel. If PowerShell blocks scripts, use a session-scoped execution policy permitted by your organization. For interactive work, start `.\.venv\Scripts\python.exe -m jupyterlab` and select **Python (KYC Garden)**. Training runs the six notebooks sequentially and tests the regenerated artifacts. Stop the server before retraining. Copy the source and master dataset to a teammate's machine and rerun setup and training there. Virtual environments contain machine-specific paths.

The master catalogue and generated training tables live in `datasets/`, executed notebooks in `notebooks/`, trusted model artifacts in `models/`, and plots and metrics in `results/`. The API and browser interface live in `backend/` and automated checks in `tests/`.

| Notebook | Output |
|---|---|
| 01_data_preprocessing | Clean numerical values; source/estimate audit |
| 02_eda | Category and temperature plots; numeric summaries |
| 03_training_data | Synthetic garden profiles, engineered feature rows, grouped splits |
| 04_model_training | Five fitted scikit-learn pipelines, model comparison, selected pickle and metadata |
| 05_explainability | Permutation importance, local feasibility explanations, training-support reference |
| 06_robustness | Two garden scenarios, 100 perturbations each, top-k stability and plots |

## 2. Modelling design

Each garden profile is paired with each plant in the catalogue. `kyc_core.py` converts measured inputs into 13 features: direct-light margin, light-type match, temperature and pH margins, container diameter/depth/volume margins, area margin, moisture-check interval margin, location/drainage/support matches, and seasonal match. Negative numeric feasibility margins indicate a listed requirement is not met; zero binary match means no match. Unknown values are represented by NaN, with train-fitted median imputation plus missingness indicators. Direct sun and bright indirect light are not interchangeable. The 3-hour limit for some indirect-light plants and all synthetic teacher thresholds are conservative illustrative assumptions rather than verified species-specific limits.

The binary target is generated from the same provisional teacher rules, not independently observed plant growth. It rejects known hard mismatches, requires recorded temperature and pH margins, allows one soft mismatch and limits the magnitude of temperature/pH deviation. Unverified hard checks can pass as conditional rather than being labelled verified. Classifiers are trained to imitate this teacher. The train/validation/test split is grouped by complete garden profile, so candidate rows from a single garden cannot leak across splits. The same catalogue plants appear in all splits; this is not a test of performance on unseen plant species. Category and household safety requirements remain explicit runtime filters, not learned from the synthetic target.

Five classifiers: Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting. Each pickle contains the full imputation, scaling, and classifier pipeline. Validation average precision selects the winner. Report test average precision, ROC AUC, balanced accuracy, precision, recall, F1, precision@3, recall@3 and NDCG@3. Ranking metrics include only test profiles with at least one positive teacher label. The reference run uses 450 profiles and 34,650 plant–garden pairs; 270/90/90 profile splits. Only 242 of 6,930 test pairs are positive, so average precision is more informative than accuracy alone. All reported metrics measure synthetic-rule imitation.

The model's score is used for ranking, not a calibrated probability of actual growth. The explicit feasibility layer excludes known mismatches and unverified pet/child safety when requested, even if a model would assign a high score. An eligible candidate is not guaranteed suitable and may have a very low model score. Temperature, pH and season are scored preferences, not universal tolerances. A nearest-neighbour support reference uses the mean distance to five training feature vectors; the 95th percentile of validation distances is a warning threshold. This is synthetic-domain coverage only, not independent field evidence or a statistical confidence interval. The perturbation ranges are illustrative, not measured sensor error distributions. Invalid geometry trials are counted and excluded from the stability denominator. No-match rates and overlaps are reported separately from retention.

The included `models/metadata.json` records the catalogue hash and training version. The API refuses to serve a changed catalogue or a mismatched scikit-learn version. Replace `datasets/plants_master.csv` only with a compatible catalogue and rerun **all six notebooks** before restarting the API. The loader accepts aliases for temperature and source columns, numeric month lists separated by semicolons/commas, and missing tokens; inspect the real replacement schema and audit first. The unprovided 123-record catalogue has not been tested. The bundled tests assert the original dataset counts; update these expectations if replacing the catalogue. The API currently caps `limit` at 77, adjust the query limit for an expanded catalogue if needed.

## 3. Test directly in Jupyter

In any notebook after training:

```python
from kyc_core import Garden, load_catalogue, recommend, robustness, ROOT
import pickle
with open(ROOT / 'models/recommendation_pipeline.pkl', 'rb') as f:
    pipeline = pickle.load(f)
plants = load_catalogue()
garden = Garden(category='vegetable')
recommend(garden, plants, pipeline, limit=5)
robustness(garden, plants, pipeline, trials=100)
```

For plant-to-conditions, simply query the catalogue:

```python
plants.loc[plants.plant_id == 'tomato'].T
```

## 4. Optional backend and demonstration frontend

From the project root:

```bash
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8001
```

- `http://127.0.0.1:8001/` — browser interface with both directions and stability testing.
- `http://127.0.0.1:8001/docs` — Swagger UI.
- `GET /health` checks that the service loaded its artifacts.
- `GET /metadata` — model/dataset information.
- `GET /plants?q=tomato` — catalogue search.
- `GET /plants/tomato` — detailed requirements.
- `POST /recommend?limit=5` — ML-ranked, rule-filtered conditional plants and synthetic support flags.
- `POST /robustness?trials=100` — stability statistics.

Example Postman request: POST `http://127.0.0.1:8001/recommend?limit=5`, Body → raw → JSON:

```json
{"location":"balcony","sunlight_hours":4,"indirect_light":true,"temperature_c":26,"ph":6.5,"diameter_cm":30,"depth_cm":25,"volume_l":12,"space_m2":2,"water_check_days":1,"month":11,"drainage":true,"support":true,"category":"vegetable","pet_safe_only":false,"child_safe_only":false}
```

With your existing ngrok installation, `ngrok http 8001` exposes the local demo. To keep the exact same URL, use your configured static domain and your authorized ngrok setup; this project does not allocate a domain, start ngrok, or guarantee a public URL. No authentication or rate limiting is provided; do not expose sensitive information or treat the demo as a production service.

## 5. Reproducibility and results

Run `.\.venv\Scripts\python.exe -m pytest tests/ -v` from the root. See PROJECT_STATUS.md for the Windows verification results, results/model_comparison.csv for all five classifiers, and results/sensitivity.csv for individual input perturbations.

## 6. Next steps for a genuine ML project

1. Have a horticulturist or agricultural extension officer validate the plant thresholds, cultivar assumptions and local seasons. Obtain the actual expanded research CSV if desired.
2. Collect independent planting attempts (including failures) with garden ID, plant/cultivar, measured inputs, sowing date, pot/medium details, watering, pest/disease notes, outcome, harvest/yield or health metric, and observation duration. Record missing measurements rather than substituting invented labels. A curated input/outcome data template is included in `datasets/observed_outcomes_template.csv`, with headers only.
3. Define and validate a meaningful outcome separately for edible crops and ornamentals, split real observations by site/garden and time, and evaluate against both the rule baseline and simple ML baselines. Do not mix synthetic and observed labels without explicit source tags and independent holdout evaluation.
4. Add reliable local humidity/rainfall and N/P/K only when there are data and a clear use case; no unsupported inputs or fake precision have been added to this module. Preserve the original field-crop work separately.

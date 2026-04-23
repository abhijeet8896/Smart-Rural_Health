# Health Risk Predictor — MLOps Edition

A polished multi-disease health risk prediction system with a dynamic, disease-selection-based UI and full MLOps integration.

---

## Project Structure

```
health_risk_predictor_mlops/
├── api/
│   ├── app.py                     # Flask API
│   ├── templates/index.html       # Dynamic UI (3-step flow)
│   └── static/
│       ├── style.css              # Medical dark theme
│       └── app.js                 # Disease selection + dynamic forms
├── utils/
│   └── model_utils.py             # Pipeline builder + version helpers
├── data/                          # diabetes_v1.csv, heart_v1.csv …
├── models/                        # diabetes_model_v1.pkl …
├── logs/                          # app.log (auto-created)
├── mlruns/                        # MLflow runs (auto-created)
├── train_diabetes.py
├── train_heart.py
├── train_kidney.py
├── train_liver.py
├── train_all.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Add datasets (rename Kaggle CSVs)
cp diabetes.csv              data/diabetes_v1.csv
cp heart.csv                 data/heart_v1.csv
cp kidney_disease.csv        data/kidney_disease_v1.csv
cp indian_liver_patient.csv  data/indian_liver_patient_v1.csv

# 3. Train all models
python train_all.py

# 4. Run API
python api/app.py
# Open http://localhost:5000

# 5. View MLflow UI (separate terminal)
mlflow ui --port 5001
# Open http://localhost:5001
```

---

## UI Flow

```
Step 1: Select disease  →  Step 2: Fill fields  →  Step 3: See result
```

- Disease selection highlights active card
- Fields load dynamically from `/features/<disease>` (served by Flask)
- Inline validation before submit
- Animated probability bar in result

---

## API Endpoints

| Method | Path                  | Description                              |
|--------|-----------------------|------------------------------------------|
| GET    | /                     | Web UI                                   |
| POST   | /predict              | `{ "disease": "diabetes", ...fields }` → result |
| GET    | /features/\<disease\> | Feature metadata for dynamic form        |
| GET    | /health               | Liveness + model load status             |

### Example
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"disease":"diabetes","Glucose":148,"BMI":33.6,"Age":50,
       "Pregnancies":6,"BloodPressure":72,"SkinThickness":35,
       "Insulin":0,"DiabetesPedigreeFunction":0.627}'
```
Response:
```json
{
  "disease": "diabetes",
  "risk": "High Risk",
  "probability": 0.74,
  "model_version": 1
}
```

---

## Docker

```bash
# Option A: API only
docker build -t health-risk-predictor .
docker run -p 5000:5000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/logs:/app/logs \
  health-risk-predictor

# Option B: API + MLflow UI
docker-compose up --build
# API  → http://localhost:5000
# MLflow → http://localhost:5001
```

---

## MLOps Summary

| Feature             | Implementation                                       |
|---------------------|------------------------------------------------------|
| Experiment tracking | MLflow — one experiment per disease                  |
| Logged params       | n_estimators, random_state, data_version, features   |
| Logged metrics      | accuracy                                             |
| Data versioning     | `data/<disease>_v<N>.csv` naming convention          |
| Model versioning    | `models/<disease>_model_v<N>.pkl` auto-incremented   |
| ML pipeline         | sklearn `Pipeline(scaler → classifier)` per model    |
| API logging         | Python logging → `logs/app.log`                      |
| Docker              | Single-stage Dockerfile + docker-compose             |
| CI/CD               | GitHub Actions: lint → smoke test → Docker build     |

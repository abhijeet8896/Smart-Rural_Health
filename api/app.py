"""
api/app.py
Flask API for multi-disease health risk prediction.

MLOps features:
- Loads the latest versioned sklearn Pipeline per disease at startup
- /predict accepts { "disease": "diabetes", ...features... }
- /features/<disease> returns field metadata for dynamic UI
- Structured JSON responses with model_version
- Full request / prediction / error logging -> logs/app.log
"""

import logging
import os
import sys

import pandas as pd
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.model_utils import load_latest_pipeline

# Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("health_api")

app = Flask(__name__, template_folder="templates", static_folder="static")

# Feature UI metadata: label, placeholder, min, max, step
FEATURE_META = {
    "Pregnancies":               {"label": "Pregnancies",                   "placeholder": "e.g. 2",    "min": 0,   "max": 20,   "step": 1},
    "Glucose":                   {"label": "Glucose (mg/dL)",               "placeholder": "e.g. 120",  "min": 0,   "max": 300,  "step": 1},
    "BloodPressure":             {"label": "Blood Pressure (mm Hg)",        "placeholder": "e.g. 72",   "min": 0,   "max": 200,  "step": 1},
    "SkinThickness":             {"label": "Skin Thickness (mm)",           "placeholder": "e.g. 23",   "min": 0,   "max": 100,  "step": 1},
    "Insulin":                   {"label": "Insulin (uU/mL)",               "placeholder": "e.g. 85",   "min": 0,   "max": 900,  "step": 1},
    "BMI":                       {"label": "BMI",                           "placeholder": "e.g. 28.5", "min": 0,   "max": 80,   "step": 0.1},
    "DiabetesPedigreeFunction":  {"label": "Diabetes Pedigree Function",    "placeholder": "e.g. 0.47", "min": 0,   "max": 3,    "step": 0.01},
    "Age":                       {"label": "Age (years)",                   "placeholder": "e.g. 35",   "min": 1,   "max": 120,  "step": 1},
    "age":                       {"label": "Age (years)",                   "placeholder": "e.g. 52",   "min": 1,   "max": 120,  "step": 1},
    "sex":                       {"label": "Sex (1=Male, 0=Female)",        "placeholder": "0 or 1",    "min": 0,   "max": 1,    "step": 1},
    "cp":                        {"label": "Chest Pain Type (0-3)",         "placeholder": "0 to 3",    "min": 0,   "max": 3,    "step": 1},
    "trestbps":                  {"label": "Resting Blood Pressure",        "placeholder": "e.g. 130",  "min": 80,  "max": 220,  "step": 1},
    "chol":                      {"label": "Serum Cholesterol (mg/dL)",     "placeholder": "e.g. 240",  "min": 100, "max": 600,  "step": 1},
    "fbs":                       {"label": "Fasting Blood Sugar >120",      "placeholder": "0 or 1",    "min": 0,   "max": 1,    "step": 1},
    "restecg":                   {"label": "Resting ECG Results (0-2)",     "placeholder": "0 to 2",    "min": 0,   "max": 2,    "step": 1},
    "thalach":                   {"label": "Max Heart Rate Achieved",       "placeholder": "e.g. 150",  "min": 60,  "max": 250,  "step": 1},
    "exang":                     {"label": "Exercise Induced Angina",       "placeholder": "0 or 1",    "min": 0,   "max": 1,    "step": 1},
    "oldpeak":                   {"label": "ST Depression (Oldpeak)",       "placeholder": "e.g. 1.4",  "min": 0,   "max": 10,   "step": 0.1},
    "slope":                     {"label": "Slope of Peak ST (0-2)",        "placeholder": "0 to 2",    "min": 0,   "max": 2,    "step": 1},
    "ca":                        {"label": "Major Vessels Colored (0-4)",   "placeholder": "0 to 4",    "min": 0,   "max": 4,    "step": 1},
    "thal":                      {"label": "Thalassemia (0-3)",             "placeholder": "0 to 3",    "min": 0,   "max": 3,    "step": 1},
    "Total_Bilirubin":           {"label": "Total Bilirubin",               "placeholder": "e.g. 0.9",  "min": 0,   "max": 75,   "step": 0.1},
    "Direct_Bilirubin":          {"label": "Direct Bilirubin",              "placeholder": "e.g. 0.2",  "min": 0,   "max": 20,   "step": 0.1},
    "Alkaline_Phosphotase":      {"label": "Alkaline Phosphotase",          "placeholder": "e.g. 187",  "min": 0,   "max": 2200, "step": 1},
    "Alamine_Aminotransferase":  {"label": "Alamine Aminotransferase",      "placeholder": "e.g. 16",   "min": 0,   "max": 2000, "step": 1},
    "Aspartate_Aminotransferase":{"label": "Aspartate Aminotransferase",    "placeholder": "e.g. 18",   "min": 0,   "max": 5000, "step": 1},
    "Total_Protiens":            {"label": "Total Proteins (g/dL)",         "placeholder": "e.g. 6.8",  "min": 0,   "max": 10,   "step": 0.1},
    "Albumin":                   {"label": "Albumin (g/dL)",                "placeholder": "e.g. 3.3",  "min": 0,   "max": 6,    "step": 0.1},
    "Albumin_and_Globulin_Ratio":{"label": "Albumin / Globulin Ratio",      "placeholder": "e.g. 0.9",  "min": 0,   "max": 3,    "step": 0.01},
    "Gender":                    {"label": "Gender (1=Male, 0=Female)",     "placeholder": "0 or 1",    "min": 0,   "max": 1,    "step": 1},
}

DISEASE_FEATURES = {
    "diabetes": ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                 "Insulin","BMI","DiabetesPedigreeFunction","Age"],
    "heart":    ["age","sex","cp","trestbps","chol","fbs","restecg",
                 "thalach","exang","oldpeak","slope","ca","thal"],
    "kidney":   [],
    "liver":    ["Age","Gender","Total_Bilirubin","Direct_Bilirubin",
                 "Alkaline_Phosphotase","Alamine_Aminotransferase",
                 "Aspartate_Aminotransferase","Total_Protiens",
                 "Albumin","Albumin_and_Globulin_Ratio"],
}

DISEASES   = ["diabetes", "heart", "kidney", "liver"]
_pipelines = {}
_versions  = {}

for _d in DISEASES:
    _pipe, _ver = load_latest_pipeline(_d)
    _pipelines[_d] = _pipe
    _versions[_d]  = _ver
    if _pipe:
        logger.info("Loaded %s model v%d", _d, _ver)
    else:
        logger.warning("No trained model for '%s' — run train_%s.py first.", _d, _d)


def _get_features(disease):
    pipe = _pipelines.get(disease)
    if pipe is not None:
        try:
            return list(pipe.feature_names_in_)
        except AttributeError:
            pass
    return DISEASE_FEATURES.get(disease, [])


def _enrich(features):
    result = []
    for f in features:
        meta = FEATURE_META.get(f, {"label": f, "placeholder": "", "min": 0, "max": 9999, "step": 1})
        result.append({"name": f, **meta})
    return result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/features/<disease>", methods=["GET"])
def get_features(disease):
    if disease not in DISEASES:
        return jsonify({"error": f"Unknown disease '{disease}'"}), 404
    return jsonify({"disease": disease, "features": _enrich(_get_features(disease))})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        logger.warning("[PREDICT] No JSON body")
        return jsonify({"error": "No JSON body received"}), 400

    disease = data.get("disease", "").lower()
    if disease not in DISEASES:
        return jsonify({"error": f"Unknown disease. Choose from: {DISEASES}"}), 400

    logger.info("[REQUEST] disease=%s keys=%s", disease, list(data.keys()))

    pipe = _pipelines.get(disease)
    if pipe is None:
        return jsonify({"error": f"Model for '{disease}' not loaded. Train it first."}), 503

    features = _get_features(disease)
    try:
        row   = {f: float(data.get(f, 0)) for f in features}
        df    = pd.DataFrame([row])
        pred  = pipe.predict(df)[0]
        proba = float(pipe.predict_proba(df)[0][1])
        risk  = "High Risk" if int(pred) == 1 else "Low Risk"

        logger.info("[PREDICT] disease=%s risk=%s prob=%.4f input=%s", disease, risk, proba, row)

        return jsonify({
            "disease":       disease,
            "risk":          risk,
            "probability":   round(proba, 4),
            "model_version": _versions[disease],
        })
    except Exception as exc:
        logger.error("[ERROR] disease=%s error=%s", disease, exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "models": {d: ("loaded" if _pipelines[d] else "not loaded") for d in DISEASES},
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

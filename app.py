import json
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from predict import (
    BEST_MODEL_NAME,
    BEST_THRESHOLD,
    FEATURE_IMPORTANCE_PATH,
    METADATA,
    METADATA_PATH,
    MODEL_PATH,
    ARTIFACT_DIR,
    load_feature_importance,
    predict_once,
    project_dimensions,
    what_if,
)


ROOT = Path(__file__).resolve().parent
FIGURE_DIR = ARTIFACT_DIR / "figures"

app = FastAPI(
    title="ICO Funding Confidence API",
    description="Backend API for the ICO Funding Confidence dashboard.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FIGURE_DIR.exists():
    app.mount(
        "/artifacts/figures",
        StaticFiles(directory=str(FIGURE_DIR)),
        name="figures",
    )

_model = None


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float):
        return None if np.isnan(value) else value
    if pd.isna(value):
        return None
    return value


def read_json(path, fallback=None):
    if fallback is None:
        fallback = {}
    try:
        return json_safe(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return fallback


def read_csv_records(path, limit=None):
    try:
        frame = pd.read_csv(path)
    except Exception:
        return []

    if len(frame.columns) and str(frame.columns[0]).startswith("Unnamed"):
        frame = frame.rename(columns={frame.columns[0]: "model"})
    if limit:
        frame = frame.head(limit)
    return json_safe(frame.replace({np.nan: None}).to_dict(orient="records"))


def get_figure_list():
    if not FIGURE_DIR.exists():
        return []
    return [
        {
            "name": name,
            "title": Path(name).stem.split("_", 1)[-1].replace("_", " "),
            "url": f"/artifacts/figures/{quote(name)}",
        }
        for name in sorted(item.name for item in FIGURE_DIR.iterdir())
        if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}
    ]


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/")
def root():
    return {
        "ok": True,
        "service": "ICO Funding Confidence API",
        "model": BEST_MODEL_NAME,
        "threshold": round(BEST_THRESHOLD, 2),
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "ok": METADATA_PATH.exists() and MODEL_PATH.exists(),
        "python": "fastapi",
        "metadataExists": METADATA_PATH.exists(),
        "modelExists": MODEL_PATH.exists(),
        "figures": len(get_figure_list()),
    }


@app.get("/api/metadata")
def metadata():
    return {
        "ok": True,
        "metadata": read_json(METADATA_PATH, METADATA),
        "evaluation": read_csv_records(ARTIFACT_DIR / "final_test_evaluation.csv"),
        "validation": read_csv_records(ARTIFACT_DIR / "validation_model_comparison.csv"),
        "featureImportance": read_csv_records(FEATURE_IMPORTANCE_PATH, limit=12),
        "featureAudit": read_csv_records(ARTIFACT_DIR / "feature_audit.csv"),
        "scenarioCheck": read_csv_records(ARTIFACT_DIR / "scenario_probability_check.csv"),
        "dataQuality": read_json(ARTIFACT_DIR / "data_quality_report.json"),
        "figures": get_figure_list(),
    }


@app.post("/api/predict")
def predict(payload: dict = Body(default_factory=dict)):
    if not MODEL_PATH.exists():
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Model tidak ditemukan: {MODEL_PATH}"},
        )

    try:
        model = get_model()
        prediction = predict_once(model, payload)
        engineered_input = prediction.pop("engineered_input")
        output = {
            "ok": True,
            **prediction,
            "project_dimensions": project_dimensions(payload, engineered_input),
            "strategy_configurator": what_if(model, payload),
            "feature_contribution": load_feature_importance(),
            "metadata": {
                "target": METADATA.get("target"),
                "selection_metric": METADATA.get("selection_metric"),
                "target_definition": METADATA.get("target_definition"),
            },
        }
        return json_safe(output)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error": str(exc),
                "hint": "Pastikan versi dependency Python cocok dengan artifacts model.",
            },
        )

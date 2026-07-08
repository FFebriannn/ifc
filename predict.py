import json
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "ico_final_model_pipeline.pkl"
METADATA_PATH = ARTIFACT_DIR / "ico_final_model_metadata.json"
FEATURE_IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"


try:
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn.compose._column_transformer as sklearn_column_transformer
except Exception as exc:
    print(json.dumps({
        "ok": False,
        "error": f"Dependency Python belum lengkap: {exc}",
        "hint": "Jalankan: pip install -r requirements.txt"
    }))
    sys.exit(0)


if not hasattr(sklearn_column_transformer, "_RemainderColsList"):
    class _RemainderColsList(list):
        """Compatibility shim for pipelines pickled with scikit-learn 1.6.x."""

    sklearn_column_transformer._RemainderColsList = _RemainderColsList


MISSING_MARKERS = {"", "nan", "none", "null", "not set", "pending"}
NOISE_PATTERN = re.compile(
    r"(street|suite|avenue|road|floor|switzerland|estonia|singapore|gibraltar|"
    r"cayman|hong kong|united states|ticker:|www\.|http|@|telegram|twitter)",
    flags=re.IGNORECASE,
)
CATEGORY_ALIASES = {
    "blockchain": "Blockchain Service",
    "blockchain platform": "Platform",
    "dapp": "Platform",
    "data service": "Blockchain Service",
    "dex": "Exchange",
    "trading": "Exchange",
    "market": "Marketplace",
    "network": "Protocol",
    "smart contract": "Protocol",
    "governance token": "Protocol",
    "finance": "DeFi",
    "investment": "DeFi",
    "lending": "DeFi",
    "stablecoin": "DeFi",
    "currency": "DeFi",
    "payments": "DeFi",
    "verification": "Blockchain Service",
    "mining": "Blockchain Service",
}
CORE_CATEGORIES = {
    "Artificial Intelligence",
    "Blockchain Service",
    "DeFi",
    "Exchange",
    "Gaming",
    "Marketplace",
    "Platform",
    "Protocol",
    "Social Network",
    "Wallet",
    "Other",
    "Unknown",
}


def load_json(path, default=None):
    if default is None:
        default = {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


METADATA = load_json(METADATA_PATH)
ALL_FEATURES = METADATA.get("all_features", [])
BEST_THRESHOLD = float(METADATA.get("best_threshold", 0.5))
BEST_MODEL_NAME = METADATA.get("best_model_name", "Final Model")


def clean_text(value, default="Unknown"):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    text = re.sub(r"\s+", " ", str(value)).strip()
    return default if text.lower() in MISSING_MARKERS else text


def clean_category(value, max_len=60):
    text = clean_text(value)
    if text == "Unknown":
        return text
    if len(text) > max_len or NOISE_PATTERN.search(text):
        return "Unknown"
    return text


def clean_project_category(value):
    text = clean_category(value)
    if text == "Unknown":
        return text
    normalized = CATEGORY_ALIASES.get(text.lower(), text)
    return normalized if normalized in CORE_CATEGORIES else "Other"


def clean_role_of_token(value):
    text = clean_category(value, max_len=45)
    if text == "Unknown":
        return text
    if "," in text or re.search(r"\d{2,}", text):
        return "Unknown"
    return text


def normalize_number_text(text):
    value = str(text).replace("$", "").replace("USD", "").replace("usd", "").replace(" ", "")
    if "," in value and "." in value:
        value = value.replace(",", "")
    elif value.count(",") == 1 and len(value.split(",")[-1]) <= 2:
        value = value.replace(",", ".")
    else:
        value = value.replace(",", "")
    try:
        return float(value)
    except ValueError:
        return np.nan


def parse_numeric_amount(value, require_currency=False):
    if value is None:
        return np.nan
    try:
        if pd.isna(value):
            return np.nan
    except Exception:
        pass

    text = str(value).strip()
    lower = text.lower()
    if lower in MISSING_MARKERS or "pending" in lower or "market & returns" in lower:
        return np.nan
    if require_currency and ("$" not in text and "usd" not in lower):
        return np.nan
    match = re.search(r"\d[\d,.]*", text)
    return normalize_number_text(match.group()) if match else np.nan


def parse_percentage(value):
    if value is None:
        return np.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.search(r"(\d[\d,.]*)\s*%", str(value))
    if match:
        return normalize_number_text(match.group(1))
    parsed = parse_numeric_amount(value)
    return parsed if not pd.isna(parsed) else np.nan


def parse_token_price_usd(value):
    if value is None:
        return np.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if "usd" not in str(value).lower():
        return parse_numeric_amount(value)
    text = str(value).lower()
    for pattern in [r"=\s*\$?\s*(\d[\d,.]*)\s*usd", r"\$?\s*(\d[\d,.]*)\s*usd"]:
        match = re.search(pattern, text)
        if match:
            return normalize_number_text(match.group(1))
    return np.nan


def extract_accepts(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        text = ",".join(str(item) for item in value).upper()
    else:
        text = str(value).upper()
    currencies = ["ETH", "BTC", "USDT", "USDC", "BNB", "BUSD", "DOT", "ADA", "SOL", "AVAX", "MATIC"]
    return [currency for currency in currencies if re.search(rf"\b{currency}\b", text)]


def count_list_items(value):
    if value is None:
        return 0
    text = clean_text(value, default="")
    return len([item for item in text.split(",") if item.strip()]) if text else 0


def bool_int(value):
    if isinstance(value, bool):
        return int(value)
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    return 1 if str(value).strip().lower() in {"1", "true", "yes", "y", "on"} else 0


def numeric_input(data, *keys, default=np.nan):
    for key in keys:
        value = data.get(key)
        if value is not None and value != "":
            return parse_numeric_amount(value) if isinstance(value, str) else value
    return default


def percentage_input(data, *keys, default=np.nan):
    for key in keys:
        value = data.get(key)
        if value is not None and value != "":
            return parse_percentage(value)
    return default


def token_price_input(data, default=np.nan):
    if data.get("token_price_usd") not in (None, ""):
        return parse_token_price_usd(data.get("token_price_usd"))
    if data.get("ico_token_price") not in (None, ""):
        return parse_token_price_usd(data.get("ico_token_price"))
    return default


def log1p_or_nan(value):
    try:
        if pd.isna(value):
            return np.nan
        if float(value) < 0:
            return np.nan
        return math.log1p(float(value))
    except Exception:
        return np.nan


def prepare_features(data):
    fundraising_goal_amount = numeric_input(data, "fundraising_goal_amount", "fundraising_goal", "goal_amount")
    total_tokens_amount = numeric_input(data, "total_tokens_amount", "total_tokens")
    token_price_usd = token_price_input(data)
    token_sale_pct = percentage_input(data, "token_sale_pct", "available_for_token_sale")
    accepts = extract_accepts(data.get("accepts"))

    cant_participate = data.get("cant_participate")
    if cant_participate not in (None, ""):
        has_geo_restriction = 1
        blocks_usa = int(bool(re.search(r"\b(USA|US|UNITED STATES)\b", str(cant_participate).upper())))
        num_blocked_countries = count_list_items(cant_participate)
    else:
        has_geo_restriction = bool_int(data.get("has_geo_restriction"))
        blocks_usa = bool_int(data.get("blocks_usa"))
        num_blocked_countries = int(numeric_input(data, "num_blocked_countries", default=0) or 0)

    end_year = numeric_input(data, "end_year")
    ico_duration_days = numeric_input(data, "ico_duration_days")

    row = {
        "category_clean": clean_project_category(data.get("category", "Unknown")),
        "role_of_token_clean": clean_role_of_token(data.get("role_of_token", "Unknown")),
        "token_type_clean": clean_category(data.get("token_type", "Unknown"), max_len=40),
        "end_year": end_year,
        "end_year_missing": int(pd.isna(end_year)),
        "has_exact_dates": bool_int(data.get("has_exact_dates", 1)),
        "ico_duration_days": ico_duration_days,
        "fundraising_goal_amount_log": log1p_or_nan(fundraising_goal_amount),
        "fundraising_goal_missing": int(pd.isna(fundraising_goal_amount)),
        "total_tokens_log": log1p_or_nan(total_tokens_amount),
        "total_tokens_missing": int(pd.isna(total_tokens_amount)),
        "token_price_usd_log": log1p_or_nan(token_price_usd),
        "token_price_missing": int(pd.isna(token_price_usd)),
        "token_sale_pct": token_sale_pct,
        "token_sale_pct_missing": int(pd.isna(token_sale_pct)),
        "interest_level": int(numeric_input(data, "interest_level", default=0) or 0),
        "accepts_ETH": int("ETH" in accepts),
        "accepts_BTC": int("BTC" in accepts),
        "accepts_USDT": int("USDT" in accepts),
        "accepts_USDC": int("USDC" in accepts),
        "accepts_BNB": int("BNB" in accepts),
        "num_currencies": len(accepts),
        "has_geo_restriction": has_geo_restriction,
        "blocks_usa": blocks_usa,
        "num_blocked_countries": num_blocked_countries,
        "has_whitelist": bool_int(data.get("has_whitelist")),
        "has_personal_cap": bool_int(data.get("has_personal_cap")),
        "has_token_issue_info": bool_int(data.get("has_token_issue_info")),
    }

    return pd.DataFrame([row])[ALL_FEATURES], row


def load_feature_importance(limit=8):
    if not FEATURE_IMPORTANCE_PATH.exists():
        return []
    try:
        df = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(limit)
    except Exception:
        return []
    items = []
    for _, row in df.iterrows():
        name = str(row.get("feature", ""))
        display_name = name.replace("num__", "").replace("cat__", "").replace("_", " ")
        items.append({
            "feature": name,
            "display_name": display_name,
            "importance": round(float(row.get("importance", 0)), 4),
        })
    return items


def project_dimensions(data, engineered_row):
    interest = int(engineered_row.get("interest_level", 0) or 0)
    accepts = extract_accepts(data.get("accepts"))
    fundraising_goal = numeric_input(data, "fundraising_goal_amount", "goal_amount")
    token_type = clean_category(data.get("token_type", "Unknown"), max_len=40)
    role_of_token = clean_role_of_token(data.get("role_of_token", "Unknown"))

    if pd.isna(fundraising_goal):
        readiness = 50
    elif fundraising_goal < 1_000_000:
        readiness = 75
    elif fundraising_goal < 5_000_000:
        readiness = 85
    elif fundraising_goal < 20_000_000:
        readiness = 70
    else:
        readiness = 55

    geo_penalty = 0
    if engineered_row.get("has_geo_restriction"):
        geo_penalty += 15
    if engineered_row.get("blocks_usa"):
        geo_penalty += 15
    geo_penalty += min(int(engineered_row.get("num_blocked_countries", 0)) * 3, 30)

    token_strength = 45
    if token_type != "Unknown":
        token_strength += 25
    if role_of_token != "Unknown":
        token_strength += 20
    if token_type in {"ERC20", "BEP-20", "Solana", "Polygon", "Own blockchain"}:
        token_strength += 5
    if role_of_token in {"Utility", "Governance"}:
        token_strength += 5

    return {
        "token_strength": round(min(token_strength, 100), 1),
        "fundraising_readiness": round(readiness, 1),
        "transparency": round(((engineered_row.get("has_exact_dates", 1) + engineered_row.get("has_whitelist", 0)) / 2) * 100, 1),
        "community_interest": round(min((interest / 4) * 100, 100), 1),
        "payment_flexibility": round(min((len(accepts) / 5) * 100, 100), 1),
        "regulatory_simplicity": round(max(100 - geo_penalty, 0), 1),
    }


def predict_once(model, data):
    features, engineered_row = prepare_features(data)
    prob = float(model.predict_proba(features)[0, 1])
    pred_class = int(prob >= BEST_THRESHOLD)

    if prob >= 0.75:
        risk_level = "Low Risk"
    elif prob >= 0.45:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"

    return {
        "prediction_class": pred_class,
        "prediction_label": "Terdanai" if pred_class == 1 else "Pending/Belum Terdanai",
        "funded_probability": round(prob, 4),
        "funded_probability_percent": round(prob * 100, 2),
        "funding_confidence": round(prob, 4),
        "funding_confidence_percent": round(prob * 100, 2),
        "health_score": round(prob * 10, 1),
        "risk_level": risk_level,
        "threshold_used": round(BEST_THRESHOLD, 2),
        "model_name": BEST_MODEL_NAME,
        "engineered_input": engineered_row,
    }


def what_if(model, data):
    baseline = predict_once(model, data)["funded_probability_percent"]
    scenarios = []

    if not bool_int(data.get("has_whitelist")):
        modified = dict(data)
        modified["has_whitelist"] = 1
        scenarios.append(("Aktifkan Whitelist/KYC", modified))

    if not bool_int(data.get("has_exact_dates", 1)):
        modified = dict(data)
        modified["has_exact_dates"] = 1
        scenarios.append(("Perjelas Jadwal ICO", modified))

    if int(numeric_input(data, "interest_level", default=0) or 0) < 4:
        modified = dict(data)
        modified["interest_level"] = min(int(numeric_input(data, "interest_level", default=0) or 0) + 1, 4)
        scenarios.append(("Tingkatkan Minat Komunitas", modified))

    accepts = extract_accepts(data.get("accepts"))
    missing_payments = [currency for currency in ["ETH", "BTC", "USDT"] if currency not in accepts]
    if missing_payments:
        modified = dict(data)
        modified["accepts"] = sorted(set(accepts + missing_payments))
        scenarios.append(("Tambah Payment ETH/BTC/USDT", modified))

    simulations = []
    for label, modified in scenarios:
        after = predict_once(model, modified)["funded_probability_percent"]
        simulations.append({
            "strategy": label,
            "before_probability": baseline,
            "after_probability": after,
            "impact": round(after - baseline, 2),
        })
    return {
        "baseline_probability": baseline,
        "simulations": sorted(simulations, key=lambda item: item["impact"], reverse=True),
    }


def main():
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        payload = {}

    if not MODEL_PATH.exists():
        print(json.dumps({"ok": False, "error": f"Model tidak ditemukan: {MODEL_PATH}"}))
        return

    try:
        model = joblib.load(MODEL_PATH)
        prediction = predict_once(model, payload)
        engineered_input = prediction.pop("engineered_input")
        dimensions = project_dimensions(payload, engineered_input)
        output = {
            "ok": True,
            **prediction,
            "project_dimensions": dimensions,
            "strategy_configurator": what_if(model, payload),
            "feature_contribution": load_feature_importance(),
            "metadata": {
                "target": METADATA.get("target"),
                "selection_metric": METADATA.get("selection_metric"),
                "target_definition": METADATA.get("target_definition"),
            }
        }
        print(json.dumps(output, allow_nan=False))
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": str(exc),
            "hint": "Pastikan versi dependency Python cocok dengan artifacts model."
        }))


if __name__ == "__main__":
    main()

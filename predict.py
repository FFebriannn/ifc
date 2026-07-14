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
INTEREST_INSIGHTS_PATH = ARTIFACT_DIR / "interest_insights.csv"
MODEL_READY_DATASET_PATH = ARTIFACT_DIR / "ico_model_ready_dataset.csv"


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


def validate_user_input(data):
    required_fields = {
        "category": "Kategori",
        "role_of_token": "Role Token",
        "token_type": "Token Type",
    }
    for key, label in required_fields.items():
        value = clean_text(data.get(key), default="")
        if not value or value.lower() == "unknown":
            raise ValueError(f"{label} wajib diisi dan tidak boleh Unknown.")

    fundraising_goal = numeric_input(data, "fundraising_goal_amount", "fundraising_goal", "goal_amount")
    try:
        if pd.isna(fundraising_goal) or float(fundraising_goal) <= 0:
            raise ValueError
    except Exception as exc:
        raise ValueError("Fundraising Goal USD wajib diisi lebih dari 0.") from exc

    if not extract_accepts(data.get("accepts")):
        raise ValueError("Pilih minimal satu payment.")


def numeric_input(data, *keys, default=np.nan):
    for key in keys:
        value = data.get(key)
        if value is not None and value != "":
            return parse_numeric_amount(value) if isinstance(value, str) else value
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


def interest_band(value):
    try:
        value = float(value)
    except Exception:
        return "Sedang"
    if value >= 3.25:
        return "Sangat Tinggi"
    if value >= 2.5:
        return "Tinggi"
    if value >= 1.5:
        return "Sedang"
    return "Rendah"


def interest_level_from_band(label):
    return {
        "Rendah": 1,
        "Sedang": 2,
        "Tinggi": 3,
        "Sangat Tinggi": 4,
    }.get(label, 2)


def load_interest_insights():
    if INTEREST_INSIGHTS_PATH.exists():
        try:
            return pd.read_csv(INTEREST_INSIGHTS_PATH)
        except Exception:
            return pd.DataFrame()

    if not MODEL_READY_DATASET_PATH.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(MODEL_READY_DATASET_PATH)
    except Exception:
        return pd.DataFrame()

    required = {"category_clean", "token_type_clean", "interest_level"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    rows = []
    configs = [
        ("category", ["category_clean"], "Kategori"),
        ("token_type", ["token_type_clean"], "Token Type"),
        ("category_token_type", ["category_clean", "token_type_clean"], "Kategori + Token Type"),
    ]
    for dimension, group_cols, label in configs:
        grouped = (
            df.groupby(group_cols, dropna=False)
            .agg(rows=("interest_level", "size"), avg_interest=("interest_level", "mean"))
            .reset_index()
        )
        for _, row in grouped.iterrows():
            avg_interest = float(row["avg_interest"]) if not pd.isna(row["avg_interest"]) else 2
            rows.append({
                "dimension": dimension,
                "label": label,
                "category_clean": clean_text(row.get("category_clean", ""), default=""),
                "token_type_clean": clean_text(row.get("token_type_clean", ""), default=""),
                "rows": int(row["rows"]),
                "avg_interest": round(avg_interest, 3),
                "interest_band": interest_band(avg_interest),
            })
    return pd.DataFrame(rows)


def historical_interest_summary(data):
    category = clean_project_category(data.get("category", ""))
    token_type = clean_category(data.get("token_type", ""), max_len=40)
    insights = load_interest_insights()
    required_columns = {"dimension", "category_clean", "token_type_clean", "rows", "avg_interest", "interest_band"}
    if insights.empty or not required_columns.issubset(set(insights.columns)):
        return {
            "level": 2,
            "label": "Sedang",
            "basis": "default",
            "rows": 0,
            "summary": "Minat historis belum cukup terbaca dari data lama.",
        }

    def pick(mask):
        candidates = insights.loc[mask].copy()
        if candidates.empty:
            return None
        candidates = candidates.sort_values(["rows", "avg_interest"], ascending=[False, False])
        return candidates.iloc[0].to_dict()

    row = pick(
        (insights.get("dimension").eq("category_token_type"))
        & (insights.get("category_clean").eq(category))
        & (insights.get("token_type_clean").eq(token_type))
    )
    basis = "kategori dan token type"
    if row is None:
        row = pick(
            (insights.get("dimension").eq("category"))
            & (insights.get("category_clean").eq(category))
        )
        basis = "kategori"
    if row is None:
        row = pick(
            (insights.get("dimension").eq("token_type"))
            & (insights.get("token_type_clean").eq(token_type))
        )
        basis = "token type"

    if row is None:
        return {
            "level": 2,
            "label": "Sedang",
            "basis": "default",
            "rows": 0,
            "summary": "Minat historis belum cukup terbaca dari data lama.",
        }

    label = row.get("interest_band") or interest_band(row.get("avg_interest", 2))
    return {
        "level": interest_level_from_band(label),
        "label": label,
        "basis": basis,
        "rows": int(row.get("rows", 0) or 0),
        "avg_interest": round(float(row.get("avg_interest", 2) or 2), 2),
        "summary": f"Minat historis cenderung {label.lower()} berdasarkan {basis} pada data lama.",
    }


def prepare_features(data):
    # Catatan: hanya menghitung 18 fitur dashboard (ALL_FEATURES dari metadata profil
    # dashboard). Fitur khusus profil baseline (end_year, ico_duration_days,
    # total_tokens_*, token_price_*, token_sale_pct, interest_level sebagai fitur model)
    # sengaja tidak dihitung di sini karena tidak ada di form dashboard dan tidak dipakai
    # model dashboard yang aktif.
    fundraising_goal_amount = numeric_input(data, "fundraising_goal_amount", "fundraising_goal", "goal_amount")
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

    row = {
        "category_clean": clean_project_category(data.get("category", "Unknown")),
        "role_of_token_clean": clean_role_of_token(data.get("role_of_token", "Unknown")),
        "token_type_clean": clean_category(data.get("token_type", "Unknown"), max_len=40),
        "has_exact_dates": bool_int(data.get("has_exact_dates", 1)),
        "fundraising_goal_amount_log": log1p_or_nan(fundraising_goal_amount),
        "fundraising_goal_missing": int(pd.isna(fundraising_goal_amount)),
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

    return pd.DataFrame([row])[ALL_FEATURES]


def predict_once(model, data):
    validate_user_input(data)
    features = prepare_features(data)
    prob = float(model.predict_proba(features)[0, 1])
    pred_class = int(prob >= BEST_THRESHOLD)

    result_summary = (
        "Project ini mirip dengan kelompok ICO yang didanai pada data historis."
        if pred_class == 1
        else "Project ini lebih dekat ke kelompok ICO yang tidak didanai pada data historis."
    )

    return {
        "prediction_class": pred_class,
        "prediction_label": "Didanai" if pred_class == 1 else "Tidak Didanai",
        "prediction_summary": result_summary,
        "model_name": BEST_MODEL_NAME,
        "historical_interest": historical_interest_summary(data),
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
        output = {"ok": True, **prediction}
        print(json.dumps(output, allow_nan=False))
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": str(exc),
            "hint": "Pastikan versi dependency Python cocok dengan artifacts model."
        }))


if __name__ == "__main__":
    main()

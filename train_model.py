import argparse
import json
import math
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TARGET = "is_funded"
MISSING_MARKERS = {"", "nan", "none", "null", "not set", "pending"}
MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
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


def clean_text(value, default="Unknown"):
    if pd.isna(value):
        return default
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
    if "," in text or re.search(r"\d", text):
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
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    lower = text.lower()
    if lower in MISSING_MARKERS or "pending" in lower or "market & returns" in lower:
        return np.nan
    if require_currency and ("$" not in text and "usd" not in lower):
        return np.nan
    match = re.search(r"\d[\d,.]*", text)
    return normalize_number_text(match.group()) if match else np.nan


def parse_percentage(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = re.search(r"(\d[\d,.]*)\s*%", str(value))
    return normalize_number_text(match.group(1)) if match else np.nan


def parse_token_price_usd(value):
    if pd.isna(value) or "usd" not in str(value).lower():
        return np.nan
    text = str(value).lower()
    for pattern in [r"=\s*\$?\s*(\d[\d,.]*)\s*usd", r"\$?\s*(\d[\d,.]*)\s*usd"]:
        match = re.search(pattern, text)
        if match:
            return normalize_number_text(match.group(1))
    return np.nan


def parse_ico_duration_days(period_text, end_year):
    if pd.isna(period_text) or pd.isna(end_year):
        return np.nan
    text = str(period_text).replace("–", "-").replace("—", "-")
    if any(keyword in text.lower() for keyword in ["market & returns", "period isn't set", "no exact dates"]):
        return np.nan
    date_parts = re.findall(r"(\d{1,2})\s*([A-Za-z]{3,9})", text)
    if len(date_parts) < 2:
        return np.nan
    start_day, start_month_text = date_parts[0]
    end_day, end_month_text = date_parts[-1]
    start_month = MONTH_MAP.get(start_month_text[:3].lower())
    end_month = MONTH_MAP.get(end_month_text[:3].lower())
    if start_month is None or end_month is None:
        return np.nan
    end_year = int(end_year)
    start_year = end_year - 1 if start_month > end_month else end_year
    try:
        start_date = pd.Timestamp(year=start_year, month=start_month, day=int(start_day))
        end_date = pd.Timestamp(year=end_year, month=end_month, day=int(end_day))
    except ValueError:
        return np.nan
    if end_date < start_date:
        end_date = end_date + pd.DateOffset(years=1)
    return max((end_date - start_date).days + 1, 1)


def parse_interest(value):
    text = clean_text(value, default="").lower()
    if "very high" in text:
        return 4
    if "high" in text:
        return 3
    if "medium" in text:
        return 2
    if "low" in text:
        return 1
    return 0


def extract_accepts(value):
    if pd.isna(value):
        return []
    text = str(value).upper()
    currencies = ["ETH", "BTC", "USDT", "USDC", "BNB", "BUSD", "DOT", "ADA", "SOL", "AVAX", "MATIC"]
    return [currency for currency in currencies if re.search(rf"\b{currency}\b", text)]


def count_list_items(value):
    if pd.isna(value):
        return 0
    text = clean_text(value, default="")
    return len([item for item in text.split(",") if item.strip()]) if text else 0


def log1p_or_nan(value):
    if pd.isna(value):
        return np.nan
    value = float(value)
    if value < 0:
        return np.nan
    return math.log1p(value)


def deduplicate_raw(df):
    df = df.rename(columns={col: "row_id" for col in df.columns if str(col).startswith("Unnamed")})
    if "received_money.1" in df.columns and df["received_money"].astype(str).equals(df["received_money.1"].astype(str)):
        df = df.drop(columns=["received_money.1"])

    dedup_cols = [col for col in df.columns if col != "row_id"]
    before = len(df)
    df_dedup = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    return df_dedup, before - len(df_dedup)


def engineer_dataset(csv_path):
    raw = pd.read_csv(csv_path)
    raw_dedup, dropped_duplicates = deduplicate_raw(raw)
    df = raw_dedup.copy()

    df["category_clean"] = df["category"].apply(clean_project_category)
    df["role_of_token_clean"] = df["role_of_token"].apply(clean_role_of_token)
    df["token_type_clean"] = df["token_type"].apply(lambda value: clean_category(value, max_len=40))

    df["received_amount"] = df["received_money"].apply(parse_numeric_amount)
    received_status = df["received_money"].astype(str).str.strip().str.lower()
    df[TARGET] = (
        (~received_status.eq("pending"))
        & df["received_amount"].notna()
        & (df["received_amount"] > 0)
    ).astype(int)

    df["end_year"] = pd.to_numeric(df["end_date"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    df["end_year_missing"] = df["end_year"].isna().astype(int)
    df["ico_duration_days"] = df.apply(
        lambda row: parse_ico_duration_days(row.get("start_end_date_coin_sell"), row.get("end_year")),
        axis=1,
    )
    df["has_exact_dates"] = df["ico_duration_days"].notna().astype(int)

    df["fundraising_goal_amount"] = df["fundraising_goal"].apply(
        lambda value: parse_numeric_amount(value, require_currency=True)
    )
    df["fundraising_goal_missing"] = df["fundraising_goal_amount"].isna().astype(int)
    df["fundraising_goal_amount_log"] = df["fundraising_goal_amount"].apply(log1p_or_nan)

    df["total_tokens_amount"] = df["total_tokens"].apply(parse_numeric_amount)
    df["total_tokens_missing"] = df["total_tokens_amount"].isna().astype(int)
    df["total_tokens_log"] = df["total_tokens_amount"].apply(log1p_or_nan)

    df["token_price_usd"] = df["ico_token_price"].apply(parse_token_price_usd)
    df["token_price_missing"] = df["token_price_usd"].isna().astype(int)
    df["token_price_usd_log"] = df["token_price_usd"].apply(log1p_or_nan)

    df["token_sale_pct"] = df["available_for_token_sale"].apply(parse_percentage)
    df["token_sale_pct_missing"] = df["token_sale_pct"].isna().astype(int)

    df["interest_level"] = df["interest"].apply(parse_interest)
    df["accepted_currencies"] = df["accepts"].apply(extract_accepts)
    for currency in ["ETH", "BTC", "USDT", "USDC", "BNB"]:
        df[f"accepts_{currency}"] = df["accepted_currencies"].apply(lambda items, c=currency: int(c in items))
    df["num_currencies"] = df["accepted_currencies"].apply(len)

    df["has_geo_restriction"] = df["cant_participate"].notna().astype(int)
    df["blocks_usa"] = df["cant_participate"].apply(
        lambda value: int(pd.notna(value) and bool(re.search(r"\b(USA|US|UNITED STATES)\b", str(value).upper())))
    )
    df["num_blocked_countries"] = df["cant_participate"].apply(count_list_items)
    df["has_whitelist"] = df["whitelist"].apply(lambda value: int(pd.notna(value) and "YES" in str(value).upper()))
    df["has_personal_cap"] = df["min_max_personal_cap"].notna().astype(int)
    df["has_token_issue_info"] = df["token_issue"].notna().astype(int)

    return raw, df, dropped_duplicates


def feature_sets():
    categorical = ["category_clean", "role_of_token_clean", "token_type_clean"]
    visible_numerical = [
        "fundraising_goal_amount_log",
        "fundraising_goal_missing",
        "accepts_ETH",
        "accepts_BTC",
        "accepts_USDT",
        "accepts_USDC",
        "accepts_BNB",
        "num_currencies",
        "has_geo_restriction",
        "blocks_usa",
        "num_blocked_countries",
        "has_whitelist",
        "has_personal_cap",
        "has_token_issue_info",
        "has_exact_dates",
    ]
    full_numerical = [
        "end_year",
        "end_year_missing",
        "has_exact_dates",
        "ico_duration_days",
        "fundraising_goal_amount_log",
        "fundraising_goal_missing",
        "total_tokens_log",
        "total_tokens_missing",
        "token_price_usd_log",
        "token_price_missing",
        "token_sale_pct",
        "token_sale_pct_missing",
        "interest_level",
        "accepts_ETH",
        "accepts_BTC",
        "accepts_USDT",
        "accepts_USDC",
        "accepts_BNB",
        "num_currencies",
        "has_geo_restriction",
        "blocks_usa",
        "num_blocked_countries",
        "has_whitelist",
        "has_personal_cap",
        "has_token_issue_info",
    ]
    return {
        "baseline_full": {
            "categorical": categorical,
            "numerical": full_numerical,
            "features": categorical + full_numerical,
            "description": "Full historical feature set, includes advanced fields not shown in dashboard.",
        },
        "dashboard_visible": {
            "categorical": categorical,
            "numerical": visible_numerical,
            "features": categorical + visible_numerical,
            "description": "Dashboard feature set; interest is presented as historical insight, not as a user input.",
        },
    }


def interest_band(value):
    if pd.isna(value):
        return "Tidak cukup data"
    if value >= 3.25:
        return "Sangat Tinggi"
    if value >= 2.5:
        return "Tinggi"
    if value >= 1.5:
        return "Sedang"
    return "Rendah"


def build_interest_insights(df):
    configs = [
        ("category", ["category_clean"], "Kategori"),
        ("token_type", ["token_type_clean"], "Token Type"),
        ("category_token_type", ["category_clean", "token_type_clean"], "Kategori + Token Type"),
    ]
    rows = []
    for dimension, group_cols, label in configs:
        grouped = (
            df.groupby(group_cols, dropna=False)
            .agg(
                rows=("interest_level", "size"),
                avg_interest=("interest_level", "mean"),
                funded_rate=(TARGET, "mean"),
            )
            .reset_index()
        )
        for _, row in grouped.iterrows():
            values = {col: clean_text(row[col], default="Unknown") for col in group_cols}
            avg_interest = float(row["avg_interest"]) if not pd.isna(row["avg_interest"]) else np.nan
            rows.append(
                {
                    "dimension": dimension,
                    "label": label,
                    "category_clean": values.get("category_clean", ""),
                    "token_type_clean": values.get("token_type_clean", ""),
                    "rows": int(row["rows"]),
                    "avg_interest": round(avg_interest, 3) if not pd.isna(avg_interest) else np.nan,
                    "interest_band": interest_band(avg_interest),
                    "funded_rate": round(float(row["funded_rate"]), 4) if not pd.isna(row["funded_rate"]) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def dashboard_feature_mapping(features):
    definitions = {
        "category_clean": ("Kategori", "category", "Kategori setelah dibersihkan dan dinormalisasi."),
        "role_of_token_clean": ("Role Token", "role_of_token", "Role token setelah dibersihkan."),
        "token_type_clean": ("Token Type", "token_type", "Token type setelah dibersihkan."),
        "fundraising_goal_amount_log": ("Fundraising Goal USD", "fundraising_goal", "Target fundraising dalam skala log."),
        "fundraising_goal_missing": ("Fundraising Goal USD", "fundraising_goal", "Penanda jika target fundraising tidak tersedia."),
        "interest_level": ("Minat Historis", "interest", "Dihitung otomatis dari data historis, bukan input manual user."),
        "accepts_ETH": ("Payment", "accepts", "Apakah proyek menerima ETH."),
        "accepts_BTC": ("Payment", "accepts", "Apakah proyek menerima BTC."),
        "accepts_USDT": ("Payment", "accepts", "Apakah proyek menerima USDT."),
        "accepts_USDC": ("Payment", "accepts", "Apakah proyek menerima USDC."),
        "accepts_BNB": ("Payment", "accepts", "Apakah proyek menerima BNB."),
        "num_currencies": ("Payment", "accepts", "Jumlah payment yang diterima."),
        "has_geo_restriction": ("Negara/Wilayah yang Tidak Bisa Ikut", "cant_participate", "Apakah ada pembatasan negara."),
        "blocks_usa": ("Negara/Wilayah yang Tidak Bisa Ikut", "cant_participate", "Apakah USA ikut dibatasi."),
        "num_blocked_countries": ("Negara/Wilayah yang Tidak Bisa Ikut", "cant_participate", "Jumlah negara/wilayah yang dibatasi."),
        "has_whitelist": ("Whitelist/KYC", "whitelist", "Apakah proyek memakai whitelist/KYC."),
        "has_personal_cap": ("Personal Cap", "min_max_personal_cap", "Apakah ada batas kontribusi personal."),
        "has_token_issue_info": ("Token Issue Info", "token_issue", "Apakah info penerbitan token tersedia."),
        "has_exact_dates": ("Exact Dates", "start_end_date_coin_sell", "Apakah periode ICO punya tanggal jelas."),
    }
    rows = []
    for feature in features:
        ui_input, source_column, explanation = definitions.get(
            feature,
            ("-", "-", "Fitur turunan dari proses cleaning/modeling."),
        )
        rows.append(
            {
                "ui_input": ui_input,
                "source_column": source_column,
                "model_feature": feature,
                "explanation": explanation,
            }
        )
    return pd.DataFrame(rows)


def build_preprocessor(categorical, numerical):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    try:
        one_hot = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)
    except TypeError:
        one_hot = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse=False)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", one_hot),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical),
            ("cat", categorical_transformer, categorical),
        ]
    )


def build_models():
    # Catatan: notebook riset (ICO_ML_FeatureEngineering.ipynb) membandingkan 6 model,
    # termasuk XGBoost dan SVM RBF. Untuk produksi sengaja hanya 4 model. Alasannya
    # berbeda per model:
    # - XGBoost di-drop karena kalah dari Gradient Boosting di cross-validation DAN
    #   butuh library eksternal (xgboost) yang tidak ada di requirements.txt sehingga
    #   memberatkan deploy Render.
    # - SVM RBF di-drop murni karena kalah performa (peringkat 5 dari 6 di CV, kalah
    #   juga dari Random Forest & Extra Trees). SVM sudah bagian scikit-learn, jadi
    #   tidak ada masalah dependency.
    # Tanpa "doping": semua profil memakai class_weight="balanced" standar,
    # tanpa bobot khusus {0:5, 1:1}. Konsisten dengan notebook riset.
    class_weight = "balanced"
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=2,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.045,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


def binary_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_Funded": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall_Funded": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1_Funded": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Precision_Pending": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "Recall_Pending": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "F1_Pending": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "F1_Macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "AUC_ROC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan,
    }


def selection_score(metrics):
    # Tanpa "doping" bobot kelas: semua profil dipilih dengan skor berfokus F1-Macro yang
    # sama, bukan skor fokus-Pending. Sejalan dengan notebook riset (pemilihan by F1-Macro).
    # Guardrail ketimpangan kelas ditangani lewat baris sintetis (lihat synthetic_multiplier),
    # bukan lewat sample_weight/class_weight khusus.
    return 0.50 * metrics["F1_Macro"] + 0.30 * metrics["AUC_ROC"] + 0.20 * metrics["F1_Pending"]


def make_synthetic_dashboard_rows(features, multiplier):
    if multiplier <= 0:
        return pd.DataFrame(columns=features)
    rows = []
    categories = ["Unknown", "Other", "Blockchain Service", "DeFi", "Protocol"]
    token_types = ["Unknown", "NEAR Blockchain", "ERC777", "NEP-5", "BEP-20"]
    goals = [50_000, 150_000, 50_000_000, np.nan]
    for _ in range(multiplier):
        for category in categories:
            for token_type in token_types:
                for goal in goals:
                    rows.append(
                        {
                            "category_clean": category,
                            "role_of_token_clean": "Unknown" if len(rows) % 2 == 0 else "Utility",
                            "token_type_clean": token_type,
                            "fundraising_goal_amount_log": log1p_or_nan(goal),
                            "fundraising_goal_missing": int(pd.isna(goal)),
                            "interest_level": 0,
                            "accepts_ETH": 0,
                            "accepts_BTC": 0,
                            "accepts_USDT": 0,
                            "accepts_USDC": 0,
                            "accepts_BNB": 0,
                            "num_currencies": 0,
                            "has_geo_restriction": 1,
                            "blocks_usa": 1,
                            "num_blocked_countries": 8,
                            "has_whitelist": 0,
                            "has_personal_cap": 0,
                            "has_token_issue_info": 0,
                            "has_exact_dates": 0,
                        }
                    )
    return pd.DataFrame(rows)[features]


def add_training_adjustment(X_train, y_train, mode, features, synthetic_multiplier):
    if mode != "dashboard" or synthetic_multiplier <= 0:
        return X_train, y_train, 0
    synthetic_x = make_synthetic_dashboard_rows(features, synthetic_multiplier)
    synthetic_y = pd.Series(np.zeros(len(synthetic_x), dtype=int), name=TARGET)
    x_aug = pd.concat([X_train.reset_index(drop=True), synthetic_x.reset_index(drop=True)], ignore_index=True)
    y_aug = pd.concat([y_train.reset_index(drop=True), synthetic_y], ignore_index=True)
    return x_aug, y_aug, len(synthetic_x)


def optimize_threshold(y_true, y_prob):
    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.01), 2):
        metrics = binary_metrics(y_true, y_prob, threshold)
        metrics["Selection_Score"] = selection_score(metrics)
        rows.append(metrics)
    threshold_df = pd.DataFrame(rows)
    best_row = threshold_df.loc[threshold_df["Selection_Score"].idxmax()]
    return float(best_row["Threshold"]), threshold_df


def train_profile(name, mode, df_model, feature_config, out_dir, synthetic_multiplier):
    features = feature_config["features"]
    categorical = feature_config["categorical"]
    numerical = feature_config["numerical"]
    x = df_model[features]
    y = df_model[TARGET].astype(int)

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_val
    )
    x_train_aug, y_train_aug, synthetic_train_count = add_training_adjustment(
        x_train, y_train, mode, features, synthetic_multiplier
    )

    preprocessor = build_preprocessor(categorical, numerical)
    models = build_models()
    validation_rows = {}
    trained = {}
    threshold_tables = []

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", clone(model)),
            ]
        )
        print(f"[{name}] training {model_name}")
        pipeline.fit(x_train_aug, y_train_aug)
        val_prob = pipeline.predict_proba(x_val)[:, 1]
        best_threshold, threshold_df = optimize_threshold(y_val, val_prob)
        metrics = binary_metrics(y_val, val_prob, best_threshold)
        metrics["Selection_Score"] = selection_score(metrics)
        validation_rows[model_name] = metrics
        trained[model_name] = pipeline
        threshold_tables.append(threshold_df.assign(Model=model_name))

    validation_df = pd.DataFrame(validation_rows).T.sort_values("Selection_Score", ascending=False)
    best_model_name = validation_df.index[0]
    best_validation_pipeline = trained[best_model_name]
    best_threshold = float(validation_df.loc[best_model_name, "Threshold"])

    test_prob = best_validation_pipeline.predict_proba(x_test)[:, 1]
    test_metrics = binary_metrics(y_test, test_prob, best_threshold)
    test_metrics["Selection_Score"] = selection_score(test_metrics)
    final_results_df = pd.DataFrame({best_model_name: test_metrics}).T

    x_train_val_aug, y_train_val_aug, synthetic_final_count = add_training_adjustment(
        x_train_val, y_train_val, mode, features, synthetic_multiplier
    )
    final_model = clone(models[best_model_name])
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", final_model),
        ]
    )
    final_pipeline.fit(x_train_val_aug, y_train_val_aug)

    feature_importance_df = get_feature_importance(final_pipeline)
    probability_summary = pd.Series(final_pipeline.predict_proba(x)[:, 1]).describe(
        percentiles=[0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    )
    scenario_df = evaluate_scenarios(final_pipeline, features, mode)
    feature_audit = pd.DataFrame(
        {
            "feature": features,
            "type": ["categorical"] * len(categorical) + ["numerical"] * len(numerical),
            "missing_pct": [df_model[col].isna().mean() * 100 for col in features],
            "unique_count": [df_model[col].nunique(dropna=True) for col in features],
        }
    )
    feature_audit["missing_pct"] = feature_audit["missing_pct"].round(2)

    profile_dir = out_dir / name
    profile_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, profile_dir / "model_pipeline.pkl")
    df_model[features + [TARGET]].to_csv(profile_dir / "model_ready_dataset.csv", index=False)
    validation_df.to_csv(profile_dir / "validation_model_comparison.csv")
    final_results_df.to_csv(profile_dir / "final_test_evaluation.csv")
    pd.concat(threshold_tables, ignore_index=True).to_csv(profile_dir / "all_model_threshold_optimization.csv", index=False)
    threshold_df = pd.concat(threshold_tables, ignore_index=True)
    threshold_df[threshold_df["Model"].eq(best_model_name)].to_csv(profile_dir / "threshold_optimization.csv", index=False)
    feature_importance_df.to_csv(profile_dir / "feature_importance.csv", index=False)
    feature_audit.to_csv(profile_dir / "feature_audit.csv", index=False)
    dashboard_feature_mapping(features).to_csv(profile_dir / "dashboard_feature_mapping.csv", index=False)
    scenario_df.to_csv(profile_dir / "scenario_probability_check.csv", index=False)

    metadata = {
        "profile": name,
        "best_model_name": best_model_name,
        "target": TARGET,
        "target_column": TARGET,
        "target_definition": "is_funded = 1 jika received_money memiliki nilai dana valid; 0 jika Pending/tidak valid.",
        "display_metric_name": "Prediksi Pendanaan",
        "best_threshold": best_threshold,
        "selection_metric": "Selection score = 0.50*F1_Macro + 0.30*AUC_ROC + 0.20*F1_Pending",
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "all_features": features,
        "categorical_features": categorical,
        "numerical_features": numerical,
        "category_aliases": CATEGORY_ALIASES,
        "core_categories": sorted(CORE_CATEGORIES),
        "excluded_leakage_features": ["received_money", "received_amount", "sold_coins", "goal", "funding_ratio", "is_success"],
        "class_mapping": {"0": "Tidak Didanai", "1": "Didanai"},
        "feature_set_description": feature_config["description"],
        "manual_interest_input": False if mode == "dashboard" else True,
        "split_strategy": "60% train, 20% validation, 20% test after deduplication",
        "training_adjustment": {
            "mode": mode,
            "synthetic_multiplier": synthetic_multiplier if mode == "dashboard" else 0,
            "synthetic_high_risk_negatives": synthetic_train_count,
            "synthetic_high_risk_negatives_final_refit": synthetic_final_count,
            "synthetic_rows_used_only_for_training": mode == "dashboard",
            "raw_csv_modified": False,
        },
        "probability_summary_on_deduplicated_dataset": {key: float(value) for key, value in probability_summary.items()},
        "scenario_probability_check": scenario_df.to_dict(orient="records"),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }
    (profile_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "name": name,
        "profile_dir": profile_dir,
        "metadata": metadata,
        "validation": validation_df,
        "final": final_results_df,
    }


def get_feature_importance(pipeline):
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_).ravel()
    else:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_scenarios(model, features, mode):
    rows = [
        {
            "scenario": "dashboard_bad_sparse",
            "category_clean": "Unknown",
            "role_of_token_clean": "Unknown",
            "token_type_clean": "Unknown",
            "fundraising_goal_amount_log": log1p_or_nan(50_000_000),
            "fundraising_goal_missing": 0,
            "interest_level": 0,
            "accepts_ETH": 0,
            "accepts_BTC": 0,
            "accepts_USDT": 0,
            "accepts_USDC": 0,
            "accepts_BNB": 0,
            "num_currencies": 0,
            "has_geo_restriction": 1,
            "blocks_usa": 1,
            "num_blocked_countries": 8,
            "has_whitelist": 0,
            "has_personal_cap": 0,
            "has_token_issue_info": 0,
            "has_exact_dates": 0,
        },
        {
            "scenario": "dashboard_good_sample",
            "category_clean": "Platform",
            "role_of_token_clean": "Utility",
            "token_type_clean": "ERC20",
            "fundraising_goal_amount_log": log1p_or_nan(5_000_000),
            "fundraising_goal_missing": 0,
            "interest_level": 3,
            "accepts_ETH": 1,
            "accepts_BTC": 1,
            "accepts_USDT": 1,
            "accepts_USDC": 0,
            "accepts_BNB": 0,
            "num_currencies": 3,
            "has_geo_restriction": 1,
            "blocks_usa": 1,
            "num_blocked_countries": 2,
            "has_whitelist": 1,
            "has_personal_cap": 1,
            "has_token_issue_info": 1,
            "has_exact_dates": 1,
        },
    ]
    if mode == "baseline":
        for row in rows:
            row.update(
                {
                    "end_year": 2025,
                    "end_year_missing": 0,
                    "ico_duration_days": 30,
                    "total_tokens_log": log1p_or_nan(1_000_000_000),
                    "total_tokens_missing": 0,
                    "token_price_usd_log": log1p_or_nan(0.05),
                    "token_price_missing": 0,
                    "token_sale_pct": 25,
                    "token_sale_pct_missing": 0,
                }
            )
    scenarios = pd.DataFrame(rows)
    scenarios["funding_confidence"] = model.predict_proba(scenarios[features])[:, 1]
    return scenarios[["scenario", "funding_confidence"]]


def copy_dashboard_to_active_artifacts(out_dir):
    dashboard_dir = out_dir / "dashboard"
    mapping = {
        "model_pipeline.pkl": "ico_final_model_pipeline.pkl",
        "model_metadata.json": "ico_final_model_metadata.json",
        "model_ready_dataset.csv": "ico_model_ready_dataset.csv",
        "validation_model_comparison.csv": "validation_model_comparison.csv",
        "final_test_evaluation.csv": "final_test_evaluation.csv",
        "threshold_optimization.csv": "threshold_optimization.csv",
        "all_model_threshold_optimization.csv": "all_model_threshold_optimization.csv",
        "feature_importance.csv": "feature_importance.csv",
        "feature_audit.csv": "feature_audit.csv",
        "dashboard_feature_mapping.csv": "dashboard_feature_mapping.csv",
        "scenario_probability_check.csv": "scenario_probability_check.csv",
    }
    for src_name, dst_name in mapping.items():
        shutil.copy2(dashboard_dir / src_name, out_dir / dst_name)


def write_followup_audit(out_dir, raw, df_feat, duplicate_count, baseline, dashboard):
    target_counts = df_feat[TARGET].value_counts().sort_index()
    target_distribution = {str(key): int(value) for key, value in target_counts.items()}
    dashboard_metrics = dashboard["metadata"]["test_metrics"]
    baseline_metrics = baseline["metadata"]["test_metrics"]

    category_audit = (
        df_feat.groupby(["category", "category_clean"], dropna=False)[TARGET]
        .agg(rows="size", funded_rate="mean")
        .reset_index()
        .sort_values(["rows", "category_clean"], ascending=[False, True])
    )
    category_audit["funded_rate"] = category_audit["funded_rate"].round(4)
    category_audit.to_csv(out_dir / "category_cleaning_audit.csv", index=False)

    if "coin_ticker" in raw.columns and "coin_ticker" in df_feat.columns:
        raw_project_counts = raw.groupby("coin_ticker", dropna=False).size().rename("raw_rows")
        dedup_project_counts = df_feat.groupby("coin_ticker", dropna=False).size().rename("deduplicated_rows")
        project_audit = (
            pd.concat([raw_project_counts, dedup_project_counts], axis=1)
            .fillna(0)
            .astype(int)
            .assign(duplicate_rows_removed=lambda frame: frame["raw_rows"] - frame["deduplicated_rows"])
            .sort_values(["duplicate_rows_removed", "raw_rows"], ascending=False)
            .reset_index()
        )
        project_audit.to_csv(out_dir / "project_duplicate_audit.csv", index=False)

    report = {
        "raw_rows": int(len(raw)),
        "deduplicated_rows": int(len(df_feat)),
        "duplicates_removed": int(duplicate_count),
        "target_distribution": target_distribution,
        "category_count_after_cleaning": int(df_feat["category_clean"].nunique(dropna=True)),
        "role_of_token_count_after_cleaning": int(df_feat["role_of_token_clean"].nunique(dropna=True)),
        "token_type_count_after_cleaning": int(df_feat["token_type_clean"].nunique(dropna=True)),
        "active_dashboard_model": dashboard["metadata"]["best_model_name"],
        "baseline_model": baseline["metadata"]["best_model_name"],
        "dashboard_metrics": dashboard_metrics,
        "baseline_metrics": baseline_metrics,
        "final_dashboard_fields": dashboard["metadata"]["all_features"],
        "completed_todo": [
            "Deduplicate dataset without modifying raw ico.csv.",
            "Clean noisy category, role, and token type values.",
            "Normalize rare project categories into stable dashboard categories.",
            "Train separate baseline and dashboard model profiles.",
            "Use dashboard-only fields for active web predictions.",
            "Use prediction wording without exposing confidence percentage in the main dashboard output.",
            "Write active dashboard artifacts and separate baseline/dashboard artifacts.",
            "Write category and duplicate audit artifacts.",
        ],
        "remaining_risks": [
            "Target is still a proxy from received_money, not a verified real-world funding outcome.",
            "After deduplication only 539 unique rows remain, so metrics are sensitive to small test splits.",
            "Pending class has limited examples, so low-confidence predictions should be treated as screening signals.",
        ],
    }
    (out_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    todo_md = f"""# ICO Model Audit Todo

## Done
- [x] Deduplicate dataset: {len(raw):,} raw rows -> {len(df_feat):,} unique rows.
- [x] Keep raw `ico.csv` unchanged.
- [x] Clean noisy `role_of_token`, `category`, and `token_type` values.
- [x] Normalize category aliases such as `DEX` -> `Exchange`, `Market` -> `Marketplace`, and `Blockchain Platform` -> `Platform`.
- [x] Finalize dashboard feature contract: {len(dashboard["metadata"]["all_features"])} active features.
- [x] Retrain baseline and dashboard models separately.
- [x] Activate dashboard model artifacts for the web app.
- [x] Use prediction wording without exposing confidence percentage in the main dashboard output.
- [x] Save audit files: `data_quality_report.json`, `category_cleaning_audit.csv`, and `project_duplicate_audit.csv`.

## Current Model
- Active profile: dashboard
- Dashboard model: {dashboard["metadata"]["best_model_name"]}
- Baseline model: {baseline["metadata"]["best_model_name"]}
- Dashboard threshold: {dashboard["metadata"]["best_threshold"]:.2f}
- Dashboard F1 Macro: {dashboard_metrics["F1_Macro"]:.3f}
- Dashboard AUC ROC: {dashboard_metrics["AUC_ROC"]:.3f}
- Dashboard Pending Recall: {dashboard_metrics["Recall_Pending"]:.3f}

## Remaining Risks
- [ ] Replace proxy target with verified ICO outcome data if available.
- [ ] Add more real negative/Pending examples; synthetic rows are only a guardrail.
- [ ] Revalidate metrics when new rows are added because deduplicated data is small.
"""
    (out_dir / "model_audit_todo.md").write_text(todo_md, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train baseline and dashboard ICO models.")
    parser.add_argument("--csv", default="ico.csv")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--synthetic-multiplier", type=int, default=1)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    raw, df_feat, duplicate_count = engineer_dataset(args.csv)
    feature_map = feature_sets()

    dedup_path = out_dir / "ico_clean_deduplicated.csv"
    df_feat.to_csv(dedup_path, index=False)
    build_interest_insights(df_feat).to_csv(out_dir / "interest_insights.csv", index=False)

    print(f"Raw rows: {len(raw):,}")
    print(f"Deduplicated rows: {len(df_feat):,}")
    print(f"Duplicates removed: {duplicate_count:,}")
    print(f"Target distribution after dedup:\n{df_feat[TARGET].value_counts().sort_index().to_string()}")

    baseline = train_profile(
        "baseline",
        "baseline",
        df_feat,
        feature_map["baseline_full"],
        out_dir,
        synthetic_multiplier=0,
    )
    dashboard = train_profile(
        "dashboard",
        "dashboard",
        df_feat,
        feature_map["dashboard_visible"],
        out_dir,
        # Doping ringan (guardrail): default 1 set baris sintetis proyek berisiko tinggi,
        # bisa diatur lewat --synthetic-multiplier. Tujuannya agar dashboard tidak memberi
        # keyakinan tinggi pada input yang jelas kosong/berisiko. Bobot kelas tetap
        # "balanced" standar (tanpa {0:5, 1:1}). Baris sintetis HANYA dipakai saat
        # training; metrik tetap diukur pada data asli.
        synthetic_multiplier=args.synthetic_multiplier,
    )
    copy_dashboard_to_active_artifacts(out_dir)
    write_followup_audit(out_dir, raw, df_feat, duplicate_count, baseline, dashboard)

    summary = {
        "raw_rows": len(raw),
        "deduplicated_rows": len(df_feat),
        "duplicates_removed": duplicate_count,
        "baseline_model": baseline["metadata"]["best_model_name"],
        "dashboard_model": dashboard["metadata"]["best_model_name"],
        "active_profile": "dashboard",
        "dashboard_synthetic_multiplier": args.synthetic_multiplier,
        "baseline_feature_count": len(baseline["metadata"]["all_features"]),
        "dashboard_feature_count": len(dashboard["metadata"]["all_features"]),
        "dashboard_visible_features": dashboard["metadata"]["all_features"],
        "baseline_test_metrics": baseline["metadata"]["test_metrics"],
        "dashboard_test_metrics": dashboard["metadata"]["test_metrics"],
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nBaseline final:")
    print(baseline["final"].round(4).to_string())
    print("\nDashboard final:")
    print(dashboard["final"].round(4).to_string())
    print("\nDashboard scenarios:")
    print(pd.DataFrame(dashboard["metadata"]["scenario_probability_check"]).to_string(index=False))
    print(f"\nArtifacts written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()

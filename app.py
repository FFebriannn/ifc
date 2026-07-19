"""
Aplikasi Streamlit -- Prediksi Pendanaan ICO.

Aplikasi ini HANYA bertugas membaca dua artifact yang dihasilkan oleh
`notebook.ipynb` (`artifacts/best_model.joblib` dan `artifacts/metadata.json`),
menerima input pengguna, menjalankan prediksi lewat pipeline yang sudah
tersimpan, lalu menampilkan hasilnya. Tidak ada dataset yang dibaca ulang,
tidak ada proses training ulang, dan tidak ada logika preprocessing yang
ditulis ulang di sini -- semuanya sudah dibungkus di dalam `best_model.joblib`.

Struktur file ini mengikuti 4 halaman aplikasi:
    1. Dashboard          -> render_dashboard()
    2. EDA                -> render_eda()
    3. Prediksi            -> render_prediksi()
    4. Model Performance  -> render_model_performance()
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==================================================
# KONFIGURASI & KONSTANTA
# ==================================================
ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"

# Daftar mata uang pembayaran yang dikenali pipeline (harus sama persis
# dengan vocabulary yang dipakai saat training di notebook, lihat fungsi
# extract_accepts() di notebook.ipynb bagian 8.1).
PAYMENT_OPTIONS = ["ETH", "BTC", "USDT", "USDC", "BNB", "BUSD", "DOT", "ADA", "SOL", "AVAX", "MATIC"]

# Warna status prediksi, dipakai konsisten di seluruh halaman.
STATUS_COLOR = {"Didanai": "#0F9D58", "Tidak Didanai": "#D93025"}

# Label ini HANYA untuk tampilan (UI) -- nilai asli seperti "Unknown" tetap
# dikirim apa adanya ke pipeline model, supaya hasil prediksi konsisten
# dengan yang dipelajari model saat training.
TOKEN_TYPE_LABELS = {
    "Unknown": "Belum Ditentukan",
}

# Ambang jumlah data historis minimum supaya suatu kategori/token type
# dianggap cukup untuk disimpulkan hijau/merah pada Ringkasan Prediksi.
# Di bawah ambang ini, hasil dianggap "netral" (bukan otomatis hijau) --
# supaya kategori dengan sampel sangat kecil (mis. 1-5 proyek) yang
# kebetulan funded rate-nya 100% tidak diklaim sebagai pola yang kuat.
MIN_RELIABLE_N = 15

# Ikon dan warna untuk tiap status checklist Ringkasan Prediksi.
STATUS_ICON = {
    "green": ":material/check_circle:",
    "red": ":material/cancel:",
    "neutral": ":material/help:",
}
STATUS_MD_COLOR = {"green": "green", "red": "red", "neutral": "gray"}


def token_type_label(value: str) -> str:
    """
    Menerjemahkan nilai token_type mentah menjadi label yang lebih mudah
    dipahami pengguna awam (mis. "Unknown" -> "Belum Ditentukan").

    Parameter:
        value: nilai token_type asli seperti yang dipakai pipeline model.

    Return:
        Label ramah-pengguna jika ada pemetaannya di TOKEN_TYPE_LABELS,
        atau nilai aslinya apa adanya jika tidak ada pemetaan khusus.
    """
    return TOKEN_TYPE_LABELS.get(value, value)


def sorted_with_lainnya_last(options: list[str]) -> list[str]:
    """
    Mengurutkan daftar kategori secara alfabetis, tapi memaksa opsi
    "Lainnya" selalu berada di posisi paling akhir supaya daftar dropdown
    lebih mudah dibaca pengguna.

    Parameter:
        options: daftar nama kategori (boleh mengandung "Lainnya" atau tidak).

    Return:
        Daftar baru yang sudah terurut, dengan "Lainnya" di posisi terakhir.
    """
    others = sorted(o for o in options if o != "Lainnya")
    return others + ["Lainnya"] if "Lainnya" in options else others


@st.cache_resource
def load_model():
    """
    Memuat pipeline model (`best_model.joblib`) dari disk.

    Pipeline ini sudah berisi seluruh langkah preprocessing (imputasi,
    log-transform, scaling, one-hot encoding) hasil training di notebook,
    sehingga di sini tinggal dipakai untuk prediksi tanpa logika tambahan.
    Hasil load di-cache oleh Streamlit (`st.cache_resource`) supaya file
    hanya dibaca sekali selama aplikasi berjalan, bukan setiap interaksi.

    Return:
        Objek scikit-learn Pipeline yang siap dipakai untuk predict_proba().
    """
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    """
    Memuat seluruh metadata (`metadata.json`) hasil notebook.

    Metadata ini menjadi satu-satunya sumber data untuk keempat halaman
    aplikasi (statistik dataset, hasil evaluasi model, dan agregat EDA),
    sehingga aplikasi tidak perlu membaca ulang dataset mentah. Hasil load
    di-cache oleh Streamlit (`st.cache_data`) supaya file hanya dibaca
    sekali selama aplikasi berjalan.

    Return:
        Dictionary hasil parsing metadata.json.
    """
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


# ==================================================
# DASHBOARD
# ==================================================
def render_dashboard(metadata: dict) -> None:
    """
    Menampilkan halaman Dashboard: ringkasan cepat kondisi dataset dan
    model dalam bentuk kartu statistik dan tiga grafik utama.

    Parameter:
        metadata: dictionary hasil load_metadata().

    Return:
        None. Fungsi ini langsung merender komponen Streamlit ke halaman.
    """
    st.header(":material/dashboard: Dashboard")
    st.caption("Ringkasan cepat dataset, model, dan kualitas data.")

    # --------------------------------------------------
    # KARTU STATISTIK UTAMA
    # --------------------------------------------------
    # Menampilkan lima angka kunci (jumlah data, jumlah fitur, model
    # terbaik, ukuran data latih/uji) supaya pengguna langsung dapat
    # gambaran umum project tanpa perlu membaca detail lain.
    dataset_summary = metadata["dataset_summary"]
    stat_cards = [
        (":material/database: Jumlah Data", f"{dataset_summary['deduplicated_rows']:,}"),
        (":material/tune: Jumlah Fitur", f"{len(metadata['app_facing_features'])}"),
        (":material/model_training: Model Terbaik", metadata["best_model_name"]),
        (":material/school: Data Training", f"{dataset_summary['train_rows']:,}"),
        (":material/fact_check: Data Testing", f"{dataset_summary['test_rows']:,}"),
    ]
    stat_columns = st.columns(5)
    for column, (label, value) in zip(stat_columns, stat_cards):
        with column, st.container(border=True):
            st.metric(label, value)

    st.divider()

    # --------------------------------------------------
    # GRAFIK DISTRIBUSI TARGET
    # --------------------------------------------------
    # Donut chart proporsi Didanai vs Tidak Didanai, memakai warna yang
    # sama dengan yang dipakai di seluruh aplikasi untuk kedua status ini.
    target_col, category_col = st.columns(2)
    with target_col, st.container(border=True):
        st.subheader("Distribusi Target")
        target_distribution = dataset_summary["target_distribution"]
        status_labels = [metadata["class_mapping"][key] for key in target_distribution]
        status_values = list(target_distribution.values())
        status_colors = [STATUS_COLOR[label] for label in status_labels]
        fig = go.Figure(data=[go.Pie(
            labels=status_labels, values=status_values, hole=0.55, marker=dict(colors=status_colors),
        )])
        fig.update_layout(height=360, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # GRAFIK DISTRIBUSI KATEGORI
    # --------------------------------------------------
    with category_col, st.container(border=True):
        st.subheader("Distribusi Kategori")
        category_counts = pd.Series(metadata["category_distribution"]).sort_values(ascending=True)
        fig = px.bar(
            x=category_counts.values, y=category_counts.index, orientation="h",
            color=category_counts.values, color_continuous_scale="Tealgrn",
        )
        fig.update_layout(
            height=360, showlegend=False, coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10), xaxis_title="Jumlah Proyek", yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # GRAFIK MISSING VALUE
    # --------------------------------------------------
    # Menunjukkan kolom sumber fitur mana yang paling banyak kosong pada
    # data historis -- konteks penting untuk memahami keterbatasan model.
    with st.container(border=True):
        st.subheader("Missing Value per Kolom Sumber Fitur")
        missing_pct = pd.Series(metadata["missing_value_summary"]).sort_values(ascending=True)
        fig = px.bar(
            x=missing_pct.values, y=missing_pct.index, orientation="h",
            color=missing_pct.values, color_continuous_scale="Blues",
        )
        fig.update_layout(
            height=400, showlegend=False, coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10), xaxis_title="% Missing", yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)


# ==================================================
# EDA
# ==================================================
def render_eda(metadata: dict) -> None:
    """
    Menampilkan halaman EDA (Exploratory Data Analysis): empat grafik
    yang melengkapi Dashboard tanpa mengulang grafik yang sama.

    Parameter:
        metadata: dictionary hasil load_metadata().

    Return:
        None. Fungsi ini langsung merender komponen Streamlit ke halaman.
    """
    st.header(":material/insights: Exploratory Data Analysis")
    st.caption("Empat sudut pandang eksplorasi data yang melengkapi Dashboard.")

    # --------------------------------------------------
    # CORRELATION HEATMAP
    # --------------------------------------------------
    heatmap_col, country_col = st.columns(2)
    with heatmap_col, st.container(border=True):
        st.subheader("Correlation Heatmap")
        correlation_matrix = pd.DataFrame(metadata["correlation_matrix"])
        fig = px.imshow(correlation_matrix, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig.update_layout(height=460, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # DISTRIBUSI NEGARA YANG DIBATASI
    # --------------------------------------------------
    with country_col, st.container(border=True):
        st.subheader("Negara yang Paling Sering Dibatasi")
        country_counts = pd.Series(metadata["country_distribution"]).sort_values(ascending=True)
        fig = px.bar(
            x=country_counts.values, y=country_counts.index, orientation="h",
            color=country_counts.values, color_continuous_scale="Reds",
        )
        fig.update_layout(
            height=460, showlegend=False, coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10), xaxis_title="Jumlah Proyek", yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # DISTRIBUSI TOKEN TYPE
    # --------------------------------------------------
    token_type_col, outlier_col = st.columns(2)
    with token_type_col, st.container(border=True):
        st.subheader("Distribusi Token Type")
        token_type_counts = pd.Series(metadata["token_type_distribution"]).sort_values(ascending=True)
        fig = px.bar(
            x=token_type_counts.values, y=token_type_counts.index, orientation="h",
            color=token_type_counts.values, color_continuous_scale="Purp",
        )
        fig.update_layout(
            height=460, showlegend=False, coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10), xaxis_title="Jumlah Proyek", yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # SEBARAN & OUTLIER FITUR NUMERIK
    # --------------------------------------------------
    # Boxplot dibangun dari statistik lima-angka yang sudah dihitung di
    # notebook (q1/median/q3/batas bawah-atas), BUKAN dari data mentah --
    # sehingga halaman ini tidak perlu membaca dataset sama sekali.
    with outlier_col, st.container(border=True):
        st.subheader("Sebaran & Outlier Fitur Numerik (skala log)")
        outlier_summary = metadata["outlier_summary"]
        numeric_summary = metadata["numeric_feature_summary"]
        fig = go.Figure()
        goal_and_token_stats = [
            ("fundraising_goal_usd_log", "fundraising_goal_usd", "Fundraising Goal"),
            ("total_tokens_num_log", "total_tokens_num", "Total Token Supply"),
        ]
        for outlier_key, raw_key, label in goal_and_token_stats:
            stat = outlier_summary[outlier_key]
            # Median skala log dihitung dari median skala mentah, bukan disimpan
            # terpisah -- median bersifat invarian terhadap transformasi monoton
            # (log1p), jadi log(median mentah) == median(nilai yang sudah di-log).
            median_log = math.log1p(numeric_summary[raw_key]["50%"])
            fig.add_trace(go.Box(
                q1=[stat["q1"]], median=[median_log], q3=[stat["q3"]],
                lowerfence=[stat["lower_bound"]], upperfence=[stat["upper_bound"]],
                name=f"{label} ({stat['outlier_count']} outlier)",
            ))
        fig.update_layout(height=460, showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)


# ==================================================
# PREDIKSI
# ==================================================
def build_summary_checks(inputs: dict, metadata: dict) -> list[dict]:
    """
    Membuat Ringkasan Prediksi berbasis aturan (rule-based) -- BUKAN
    hasil dari model. Fungsi ini murni membandingkan input pengguna
    dengan statistik historis yang sudah dihitung di notebook.

    Setiap item checklist punya 3 kemungkinan status:
        - "green"   : sesuai pola historis ICO yang didanai.
        - "red"     : tidak sesuai pola historis ICO yang didanai.
        - "neutral" : data historisnya masih terlalu sedikit
                      (di bawah MIN_RELIABLE_N) untuk disimpulkan,
                      supaya kategori/token type dengan sampel kecil
                      tidak diklaim hijau/merah secara serampangan.

    Parameter:
        inputs: dictionary satu baris input yang sama seperti yang
            dikirim ke model (lihat pemanggil di render_prediksi()).
        metadata: dictionary hasil load_metadata().

    Return:
        List of dict, masing-masing berisi "status", "text", dan "n"
        (jumlah data historis di balik indikator tersebut).
    """
    reference_stats = metadata["reference_stats"]
    overall_funded_rate = metadata["overall_funded_rate"]
    checks = []

    # --------------------------------------------------
    # CEK 1: FUNDRAISING GOAL VS RENTANG HISTORIS
    # --------------------------------------------------
    # Hijau jika goal berada di antara P25-P75 milik proyek yang
    # historisnya berhasil didanai (bukan seluruh proyek).
    goal = inputs["fundraising_goal_usd"]
    goal_stat = reference_stats["fundraising_goal_usd"]
    goal_in_range = goal_stat["p25"] <= goal <= goal_stat["p75"]
    checks.append({
        "status": "green" if goal_in_range else "red",
        "text": (
            "Target pendanaan berada pada rentang realistis dibanding ICO yang berhasil didanai secara historis."
            if goal_in_range else
            "Target pendanaan berada di luar rentang umum ICO yang berhasil didanai secara historis."
        ),
        "n": goal_stat["n"],
    })

    # --------------------------------------------------
    # CEK 2: TOTAL TOKEN SUPPLY VS RENTANG HISTORIS
    # --------------------------------------------------
    tokens = inputs["total_tokens_num"]
    tokens_stat = reference_stats["total_tokens_num"]
    tokens_in_range = tokens_stat["p25"] <= tokens <= tokens_stat["p75"]
    checks.append({
        "status": "green" if tokens_in_range else "red",
        "text": (
            "Total suplai token berada pada rentang umum ICO yang berhasil didanai."
            if tokens_in_range else
            "Total suplai token berada di luar rentang umum ICO yang berhasil didanai."
        ),
        "n": tokens_stat["n"],
    })

    # --------------------------------------------------
    # CEK 3: FUNDED RATE KATEGORI VS RATA-RATA KESELURUHAN
    # --------------------------------------------------
    # Kalau data historis kategori ini terlalu sedikit (< MIN_RELIABLE_N),
    # hasilnya "netral" -- tidak dipaksa hijau walau funded rate-nya
    # kebetulan tinggi (rawan terjadi pada kategori dengan sampel kecil).
    category = inputs["category_clean"]
    category_sample_count = metadata["category_distribution"].get(category, 0)
    if category_sample_count < MIN_RELIABLE_N:
        checks.append({
            "status": "neutral",
            "text": f"Data historis untuk kategori \"{category}\" masih terbatas, belum cukup untuk disimpulkan.",
            "n": category_sample_count,
        })
    else:
        category_funded_rate = metadata["category_funded_rate"].get(category, overall_funded_rate)
        category_passed = category_funded_rate >= overall_funded_rate
        checks.append({
            "status": "green" if category_passed else "red",
            "text": (
                "Kategori proyek sesuai pola historis ICO yang didanai."
                if category_passed else
                "Kategori proyek historisnya cenderung lebih sulit didanai dibanding rata-rata."
            ),
            "n": category_sample_count,
        })

    # --------------------------------------------------
    # CEK 4: FUNDED RATE TOKEN TYPE VS RATA-RATA KESELURUHAN
    # --------------------------------------------------
    # Logika sama persis seperti cek kategori di atas.
    token_type = inputs["token_type_clean"]
    token_type_sample_count = metadata["token_type_distribution"].get(token_type, 0)
    if token_type_sample_count < MIN_RELIABLE_N:
        checks.append({
            "status": "neutral",
            "text": (
                f"Data historis untuk token type \"{token_type_label(token_type)}\" "
                "masih terbatas, belum cukup untuk disimpulkan."
            ),
            "n": token_type_sample_count,
        })
    else:
        token_type_funded_rate = metadata["token_type_funded_rate"].get(token_type, overall_funded_rate)
        token_type_passed = token_type_funded_rate >= overall_funded_rate
        checks.append({
            "status": "green" if token_type_passed else "red",
            "text": (
                "Jenis token yang dipilih umum digunakan pada ICO yang berhasil didanai."
                if token_type_passed else
                "Jenis token yang dipilih historisnya kurang umum pada ICO yang berhasil didanai."
            ),
            "n": token_type_sample_count,
        })

    return checks


def find_goal_quartile(goal: float, quartile_data: dict) -> str | None:
    """
    Menentukan kuartil funded-rate historis (Q1-Q4) tempat suatu nilai
    fundraising goal berada, untuk ditampilkan di grafik "Posisi
    Fundraising Goal Anda vs Data Historis".

    Parameter:
        goal: nilai fundraising goal (USD) yang diinput pengguna.
        quartile_data: dictionary `fundraising_goal_quartile_funded_rate`
            dari metadata.json, berisi range_min/range_max tiap kuartil.

    Return:
        Nama kuartil (mis. "Q1 (terendah)") tempat goal berada. Jika goal
        di luar rentang data historis, dibulatkan ke kuartil terdekat
        (paling bawah jika goal lebih kecil dari kuartil manapun, paling
        atas jika lebih besar).
    """
    for quartile_name, stat in quartile_data.items():
        if stat["range_min"] <= goal <= stat["range_max"]:
            return quartile_name
    if goal < min(stat["range_min"] for stat in quartile_data.values()):
        return next(iter(quartile_data))
    return list(quartile_data.keys())[-1]


def render_prediksi(model, metadata: dict) -> None:
    """
    Menampilkan halaman Prediksi: form input 10 fitur di kiri, hasil
    prediksi + Ringkasan Prediksi rule-based di kanan.

    Prediksi (status Didanai/Tidak Didanai) dihasilkan SATU-SATUNYA dari
    `model.predict_proba()`. Ringkasan Prediksi di bawahnya dihitung
    terpisah lewat build_summary_checks() -- murni rule-based, tidak
    memanggil model lagi -- sehingga keduanya bisa saja tidak sejalan
    untuk kasus tertentu (lihat catatan di build_summary_checks()).

    Parameter:
        model: pipeline hasil load_model(), dipakai untuk predict_proba().
        metadata: dictionary hasil load_metadata().

    Return:
        None. Fungsi ini langsung merender komponen Streamlit ke halaman.
    """
    st.header(":material/rocket_launch: Prediksi Pendanaan ICO")
    st.caption("Isi profil proyek ICO Anda untuk melihat estimasi status pendanaan berbasis pola historis.")

    # Prediksi terakhir disimpan di session_state supaya tetap tampil
    # walau pengguna mengubah widget lain (Streamlit rerun total tiap interaksi).
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None

    st.info(
        ":material/description: **Catatan:** Silakan isi data proyek berdasarkan informasi yang "
        "tersedia pada whitepaper, website resmi, atau dokumen publik proyek ICO. Hasil yang "
        "ditampilkan merupakan simulasi prediksi berdasarkan karakteristik proyek yang dimasukkan."
    )

    col_form, col_result = st.columns([1.1, 1])

    # --------------------------------------------------
    # FORM INPUT PROYEK
    # --------------------------------------------------
    with col_form, st.container(border=True):
        st.subheader("Input Proyek")

        category_col, token_type_col = st.columns(2)
        with category_col:
            category = st.selectbox(
                "Kategori", options=sorted_with_lainnya_last(metadata["category_options"]),
                index=None, placeholder="Pilih kategori",
                help="Kategori/bidang utama proyek ICO Anda, misalnya Platform, DeFi, atau Gaming.",
            )
        with token_type_col:
            # format_func hanya mengubah TAMPILAN dropdown (mis. "Unknown" jadi
            # "Belum Ditentukan") -- nilai yang benar-benar dipakai Streamlit
            # tetap nilai asli dari options, jadi tidak memengaruhi prediksi.
            token_type = st.selectbox(
                "Token Type", options=metadata["token_type_options"], index=None,
                placeholder="Pilih token type", format_func=token_type_label,
                help="Standar teknis token yang diterbitkan, misalnya ERC20 (Ethereum) atau BEP-20 (BNB Chain).",
            )

        goal_col, tokens_col = st.columns(2)
        with goal_col:
            goal_ref = metadata["reference_stats"]["fundraising_goal_usd"]
            fundraising_goal = st.number_input(
                "Fundraising Goal (USD)", min_value=0.0, value=None, step=10_000.0,
                placeholder="Contoh: 5000000",
                help=(
                    "Target dana yang ingin dikumpulkan dari ICO, dalam USD. Rentang historis ICO "
                    f"yang berhasil didanai: ${goal_ref['p25']:,.0f} – ${goal_ref['p75']:,.0f} "
                    f"(median ${goal_ref['p50']:,.0f})."
                ),
            )
        with tokens_col:
            tokens_ref = metadata["reference_stats"]["total_tokens_num"]
            total_tokens = st.number_input(
                "Total Token Supply", min_value=0.0, value=None, step=1_000_000.0,
                placeholder="Contoh: 1000000000",
                help=(
                    "Total jumlah token yang akan diterbitkan/beredar untuk proyek ini. Rentang "
                    f"historis ICO yang berhasil didanai: {tokens_ref['p25']:,.0f} – "
                    f"{tokens_ref['p75']:,.0f} token (median {tokens_ref['p50']:,.0f})."
                ),
            )

        # Jumlah metode pembayaran/negara dibatasi dihitung dari BANYAKNYA
        # opsi yang dipilih pengguna (len()), sesuai cara fitur ini dihitung
        # saat training (lihat notebook.ipynb bagian 8.1/9).
        payment_methods = st.multiselect(
            "Metode Pembayaran", options=PAYMENT_OPTIONS,
            help="Mata uang kripto yang bisa dipakai investor untuk membeli token Anda. Pilih minimal satu.",
        )
        blocked_countries = st.multiselect(
            "Negara/Wilayah yang Tidak Bisa Ikut",
            options=sorted(metadata["country_distribution"].keys()),
            help="Negara/wilayah yang investornya dilarang berpartisipasi karena regulasi setempat. Kosongkan jika tidak ada pembatasan.",
        )

        st.markdown("**Transparansi & Regulasi**")
        transparency_col1, transparency_col2 = st.columns(2)
        with transparency_col1:
            has_exact_dates = st.checkbox(
                "Tanggal ICO sudah pasti",
                help="Centang jika jadwal mulai dan berakhirnya penjualan token sudah pasti (bukan masih \"akan diumumkan\").",
            )
            has_whitelist = st.checkbox(
                "Menerapkan Whitelist/KYC",
                help="Centang jika investor wajib mendaftar/verifikasi identitas (KYC) sebelum bisa membeli token.",
            )
        with transparency_col2:
            has_personal_cap = st.checkbox(
                "Ada batas kontribusi personal",
                help="Centang jika ada batas minimum/maksimum dana yang boleh disetor oleh satu investor.",
            )
            is_governance_token = st.checkbox(
                "Token bertipe Governance",
                help="Centang jika token memberi hak suara/voting dalam keputusan proyek (bukan sekadar token utilitas).",
            )

        # --------------------------------------------------
        # LOGIKA VALIDASI INPUT
        # --------------------------------------------------
        # Bagian ini memeriksa apakah seluruh input pengguna sudah valid
        # sebelum tombol Prediksi diaktifkan. Tidak ada batas ATAS untuk
        # goal/token supply -- pengguna boleh isi nilai berapa pun asal > 0,
        # kesesuaiannya dengan data historis cukup terlihat di checklist.
        validation_errors = []
        if not category:
            validation_errors.append("Kategori wajib dipilih.")
        if not token_type:
            validation_errors.append("Token Type wajib dipilih.")
        if fundraising_goal is None or fundraising_goal <= 0:
            validation_errors.append("Fundraising Goal (USD) wajib diisi lebih dari 0.")
        if total_tokens is None or total_tokens <= 0:
            validation_errors.append("Total Token Supply wajib diisi lebih dari 0.")
        if not payment_methods:
            validation_errors.append("Pilih minimal satu metode pembayaran.")

        is_valid = len(validation_errors) == 0
        if validation_errors:
            st.warning(
                "Lengkapi input berikut sebelum memprediksi:\n"
                + "\n".join(f"- {error}" for error in validation_errors)
            )

        st.write("")
        submit_clicked = st.button(
            ":material/rocket_launch: **Prediksi Pendanaan**",
            disabled=not is_valid, type="primary", use_container_width=True,
        )

        # --------------------------------------------------
        # MEMBENTUK DATAFRAME INPUT & MENJALANKAN PREDIKSI
        # --------------------------------------------------
        # Mengubah seluruh input pengguna menjadi satu baris DataFrame
        # dengan struktur kolom yang sama seperti saat model dilatih
        # (feature_columns dari metadata.json), lalu pipeline model
        # menjalankan seluruh preprocessing secara otomatis dan
        # menghasilkan probabilitas Didanai.
        if submit_clicked and is_valid:
            prediction_inputs = {
                "category_clean": category,
                "token_type_clean": token_type,
                "fundraising_goal_usd": float(fundraising_goal),
                "total_tokens_num": float(total_tokens),
                "num_payment_currencies": len(payment_methods),
                "num_blocked_countries": len(blocked_countries),
                "has_exact_dates": int(has_exact_dates),
                "has_whitelist": int(has_whitelist),
                "has_personal_cap": int(has_personal_cap),
                "is_governance_token": int(is_governance_token),
                # Selalu 0 karena pengguna (pemilik proyek) selalu mengisi
                # kedua field ini sendiri -- lihat catatan notebook bagian 10.
                "fundraising_goal_missing": 0,
                "total_tokens_missing": 0,
            }
            input_row = pd.DataFrame([prediction_inputs])[metadata["feature_columns"]]
            funded_probability = model.predict_proba(input_row)[:, 1][0]
            predicted_class = int(funded_probability >= metadata["decision_threshold"])
            predicted_label = metadata["class_mapping"][str(predicted_class)]

            st.session_state["prediction_result"] = {
                "label": predicted_label,
                "inputs": prediction_inputs,
                "payment_methods": payment_methods,
                "blocked_countries": blocked_countries,
            }

    # --------------------------------------------------
    # PANEL HASIL PREDIKSI
    # --------------------------------------------------
    with col_result, st.container(border=True):
        st.subheader("Hasil")
        result = st.session_state["prediction_result"]

        if result is None:
            st.info("Isi data proyek lalu klik **Prediksi Pendanaan** untuk melihat hasilnya.")
        else:
            # Status besar (Didanai/Tidak Didanai) -- satu-satunya bagian
            # halaman ini yang berasal langsung dari output model.
            label = result["label"]
            color_name = "green" if label == "Didanai" else "red"
            icon = ":material/check_circle:" if label == "Didanai" else ":material/cancel:"
            st.markdown(f"# :{color_name}[{icon} {label}]")

            # --------------------------------------------------
            # RINGKASAN PREDIKSI (RULE-BASED, BUKAN DARI MODEL)
            # --------------------------------------------------
            st.markdown("**Ringkasan Prediksi**")
            checks = build_summary_checks(result["inputs"], metadata)
            green_count = sum(1 for check in checks if check["status"] == "green")
            red_count = sum(1 for check in checks if check["status"] == "red")
            neutral_count = sum(1 for check in checks if check["status"] == "neutral")
            for check in checks:
                icon = STATUS_ICON[check["status"]]
                color = STATUS_MD_COLOR[check["status"]]
                st.markdown(f":{color}[{icon} {check['text']}]")
                st.caption(f"berdasarkan {check['n']} data historis")

            summary_line = f"{green_count} indikator sejalan, {red_count} tidak sejalan dengan pola ICO yang didanai"
            if neutral_count:
                summary_line += f" ({neutral_count} indikator data historisnya masih terbatas)"
            st.caption(summary_line + ".")

            # --------------------------------------------------
            # POSISI FUNDRAISING GOAL VS KUARTIL HISTORIS
            # --------------------------------------------------
            with st.expander(":material/monitoring: Posisi Fundraising Goal Anda vs Data Historis", expanded=False):
                st.caption(
                    "Hubungan besaran goal dengan keberhasilan pendanaan historis ternyata tidak "
                    "lurus — ada \"zona\" tertentu yang funded rate-nya paling tinggi, bukan "
                    "sekadar 'makin kecil makin baik' atau 'makin besar makin baik'."
                )
                quartile_data = metadata["fundraising_goal_quartile_funded_rate"]
                user_quartile = find_goal_quartile(result["inputs"]["fundraising_goal_usd"], quartile_data)
                quartile_names = list(quartile_data.keys())
                quartile_funded_rates = [quartile_data[name]["funded_rate"] * 100 for name in quartile_names]
                # Kuartil tempat goal pengguna berada disorot hijau, sisanya abu-abu.
                bar_colors = ["#0F9D58" if name == user_quartile else "#CBD5E1" for name in quartile_names]
                fig = go.Figure(go.Bar(
                    x=quartile_names, y=quartile_funded_rates, marker_color=bar_colors,
                    text=[f"{rate:.0f}%" for rate in quartile_funded_rates], textposition="outside",
                ))
                fig.update_layout(
                    height=280, margin=dict(t=10, b=10, l=10, r=10),
                    yaxis_title="Funded Rate Historis (%)", yaxis_range=[0, 110],
                )
                st.plotly_chart(fig, use_container_width=True)
                user_quartile_stat = quartile_data[user_quartile]
                st.caption(
                    f"Goal Anda (${result['inputs']['fundraising_goal_usd']:,.0f}) berada di "
                    f"**{user_quartile}** (${user_quartile_stat['range_min']:,.0f} - "
                    f"${user_quartile_stat['range_max']:,.0f}), dari {user_quartile_stat['count']} "
                    "proyek historis pada rentang ini."
                )

            # --------------------------------------------------
            # RINGKASAN PROFIL PROYEK
            # --------------------------------------------------
            # Menampilkan kembali seluruh input yang dikirim pengguna dalam
            # bentuk tabel rapi, supaya mudah dicek ulang sebelum dipakai
            # sebagai bahan diskusi/presentasi.
            with st.expander(":material/summarize: Ringkasan Profil Proyek", expanded=True):
                prediction_inputs = result["inputs"]
                profile_rows = [
                    ("Kategori", prediction_inputs["category_clean"]),
                    ("Token Type", token_type_label(prediction_inputs["token_type_clean"])),
                    ("Fundraising Goal", f"${prediction_inputs['fundraising_goal_usd']:,.0f}"),
                    ("Total Token Supply", f"{prediction_inputs['total_tokens_num']:,.0f}"),
                    ("Metode Pembayaran", ", ".join(result["payment_methods"]) or "-"),
                    ("Negara Dibatasi", ", ".join(result["blocked_countries"]) or "Tidak ada"),
                    ("Tanggal ICO Pasti", "Ya" if prediction_inputs["has_exact_dates"] else "Tidak"),
                    ("Whitelist/KYC", "Ya" if prediction_inputs["has_whitelist"] else "Tidak"),
                    ("Personal Cap", "Ya" if prediction_inputs["has_personal_cap"] else "Tidak"),
                    ("Governance Token", "Ya" if prediction_inputs["is_governance_token"] else "Tidak"),
                ]
                profile_table = pd.DataFrame(profile_rows, columns=["Field", "Nilai"]).set_index("Field")
                st.dataframe(profile_table, use_container_width=True)


# ==================================================
# MODEL PERFORMANCE
# ==================================================
def render_model_performance(metadata: dict) -> None:
    """
    Menampilkan halaman Model Performance: tabel perbandingan 5 model
    (cross-validation dan hold-out), serta confusion matrix, ROC curve,
    dan classification report untuk model yang dipilih pengguna.

    Parameter:
        metadata: dictionary hasil load_metadata().

    Return:
        None. Fungsi ini langsung merender komponen Streamlit ke halaman.
    """
    st.header(":material/monitoring: Model Performance")
    st.caption("Perbandingan 5 model, evaluasi model terpilih, dan detail metrik.")

    # --------------------------------------------------
    # TABEL PERBANDINGAN MODEL
    # --------------------------------------------------
    # Dua tabel ditampilkan terpisah dan diberi label jelas supaya
    # metodologi notebook tetap terlihat di aplikasi: cross-validation
    # adalah DASAR pemilihan model, data uji hanya laporan hold-out akhir.
    st.subheader("Perbandingan Model")
    cv_tab, holdout_tab = st.tabs([
        "Cross-Validation (dasar pemilihan model)",
        "Data Uji (hold-out, laporan akhir)",
    ])
    with cv_tab:
        cv_comparison = pd.DataFrame(metadata["cv_comparison"]).set_index("model")
        cv_comparison = cv_comparison.sort_values("F1_Pending_mean", ascending=False).round(3)
        st.dataframe(cv_comparison, use_container_width=True)
        st.caption(f"Model terpilih (F1_Pending_mean tertinggi): **{metadata['best_model_name']}**")
    with holdout_tab:
        test_comparison = pd.DataFrame(metadata["test_comparison"]).set_index("model")
        test_comparison = test_comparison.sort_values("F1_Pending", ascending=False).round(3)
        st.dataframe(test_comparison, use_container_width=True)
        st.caption("Tabel ini murni laporan hold-out, bukan dasar pemilihan model.")

    st.divider()

    # Model yang bisa dipilih pengguna untuk dilihat detailnya, default-nya
    # adalah model yang benar-benar dipakai aplikasi (best_model_name).
    model_names = list(metadata["confusion_matrices"].keys())
    default_index = model_names.index(metadata["best_model_name"]) if metadata["best_model_name"] in model_names else 0
    selected_model = st.selectbox("Pilih model untuk detail evaluasi", options=model_names, index=default_index)

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------
    confusion_col, report_col = st.columns(2)
    with confusion_col, st.container(border=True):
        st.subheader(f"Confusion Matrix — {selected_model}")
        confusion_matrix_values = metadata["confusion_matrices"][selected_model]
        fig = go.Figure(data=go.Heatmap(
            z=confusion_matrix_values,
            x=["Prediksi: Tidak Didanai", "Prediksi: Didanai"],
            y=["Aktual: Tidak Didanai", "Aktual: Didanai"],
            text=confusion_matrix_values, texttemplate="%{text}", colorscale="Blues", showscale=False,
        ))
        fig.update_layout(height=380, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------
    with report_col, st.container(border=True):
        st.subheader(f"Classification Report — {selected_model}")
        classification_report = metadata["classification_reports"][selected_model]
        report_rows = []
        for class_name in ["Tidak Didanai", "Didanai"]:
            class_report = classification_report[class_name]
            report_rows.append({
                "Kelas": class_name, "Precision": class_report["precision"], "Recall": class_report["recall"],
                "F1-Score": class_report["f1-score"], "Support": int(class_report["support"]),
            })
        report_table = pd.DataFrame(report_rows).set_index("Kelas").round(3)
        st.dataframe(report_table, use_container_width=True)
        st.metric("Accuracy", f"{classification_report['accuracy']:.3f}")

    # --------------------------------------------------
    # ROC CURVE (SELALU MENAMPILKAN SEMUA 5 MODEL)
    # --------------------------------------------------
    # Berbeda dari confusion matrix/classification report di atas, grafik
    # ini tidak mengikuti selectbox -- selalu menampilkan kelima model
    # sekaligus supaya perbandingan langsung terlihat.
    with st.container(border=True):
        st.subheader("ROC Curve — Perbandingan 5 Model")
        fig = go.Figure()
        for model_name, roc_points in metadata["roc_curves"].items():
            fig.add_trace(go.Scatter(x=roc_points["fpr"], y=roc_points["tpr"], mode="lines", name=model_name))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random Baseline",
        ))
        fig.update_layout(
            height=460, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            margin=dict(t=10, b=10, l=10, r=10),
        )
        st.plotly_chart(fig, use_container_width=True)


# ==================================================
# NAVIGASI & ENTRY POINT
# ==================================================
def dashboard_page() -> None:
    """Wrapper halaman Dashboard untuk st.Page (memuat metadata sendiri)."""
    render_dashboard(load_metadata())


def eda_page() -> None:
    """Wrapper halaman EDA untuk st.Page (memuat metadata sendiri)."""
    render_eda(load_metadata())


def prediksi_page() -> None:
    """Wrapper halaman Prediksi untuk st.Page (memuat model & metadata sendiri)."""
    render_prediksi(load_model(), load_metadata())


def model_performance_page() -> None:
    """Wrapper halaman Model Performance untuk st.Page (memuat metadata sendiri)."""
    render_model_performance(load_metadata())


def main() -> None:
    """
    Entry point aplikasi: mengatur konfigurasi halaman, memeriksa
    ketersediaan artifact, lalu membangun navigasi menu (sidebar) di
    antara 4 halaman aplikasi.

    Return:
        None.
    """
    st.set_page_config(
        page_title="Prediksi Pendanaan ICO",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --------------------------------------------------
    # PEMERIKSAAN ARTIFACT
    # --------------------------------------------------
    # Aplikasi tidak boleh berjalan tanpa kedua artifact ini -- tanpa
    # model/metadata, tidak ada fallback baca dataset atau training ulang.
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Artifact model tidak ditemukan. Pastikan `artifacts/best_model.joblib` dan "
            "`artifacts/metadata.json` sudah dihasilkan dengan menjalankan `notebook.ipynb` "
            "sampai selesai sebelum menjalankan aplikasi ini."
        )
        st.stop()

    with st.sidebar:
        st.markdown("### :material/query_stats: ICO Funding Dashboard")
        st.caption("Prediksi kelayakan pendanaan proyek Initial Coin Offering")

    # --------------------------------------------------
    # MENU NAVIGASI 4 HALAMAN
    # --------------------------------------------------
    # st.navigation menghasilkan menu sidebar native dengan icon dan
    # highlight halaman aktif otomatis (tanpa CSS/HTML custom).
    pages = [
        st.Page(dashboard_page, title="Dashboard", icon=":material/dashboard:", default=True),
        st.Page(eda_page, title="EDA", icon=":material/insights:"),
        st.Page(prediksi_page, title="Prediksi", icon=":material/rocket_launch:"),
        st.Page(model_performance_page, title="Model Performance", icon=":material/monitoring:"),
    ]
    current_page = st.navigation(pages, position="sidebar")

    with st.sidebar:
        metadata = load_metadata()
        st.divider()
        st.caption(f"**Model aktif:** {metadata.get('best_model_name', '-')}")
        st.caption("**Dasar pemilihan:** Cross-Validation")
        st.caption(f"**Jumlah fitur:** {len(metadata.get('app_facing_features', []))}")

    current_page.run()


if __name__ == "__main__":
    main()

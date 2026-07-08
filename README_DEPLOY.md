# Deploy Guide

## 1. Backend dan Model ke Render

Backend API ada di `app.py`. API ini memakai FastAPI dan langsung meload model dari:

- `artifacts/ico_final_model_pipeline.pkl`
- `artifacts/ico_final_model_metadata.json`

Repo ini sudah punya konfigurasi Render:

- `render.yaml`
- `.python-version`
- `requirements.txt`

Langkah deploy:

1. Push project ini ke GitHub.
2. Login ke Render.
3. Klik `New > Web Service`.
4. Connect repository GitHub project ini.
5. Pilih konfigurasi dari `render.yaml` jika Render menawarkannya.
6. Jika isi manual, gunakan:

```text
Language: Python 3
Build Command: pip install -r requirements.txt
Start Command: uvicorn app:app --host 0.0.0.0 --port $PORT
Health Check Path: /api/health
Instance Type: Free
Region: Singapore
```

7. Deploy dan tunggu build selesai.
8. Tes endpoint:

```text
https://NAMA_SERVICE.onrender.com/api/health
https://NAMA_SERVICE.onrender.com/api/metadata
```

Endpoint prediksi frontend memakai:

```text
POST /api/predict
```

Catatan Render Free: web service bisa spin down setelah idle. Request berikutnya akan membangunkan service lagi, tetapi cold start bisa sekitar satu menit.

## 2. Frontend ke GitHub Pages

Frontend ada di folder `public`.

Cara yang disiapkan di repo ini memakai GitHub Actions:

1. Di GitHub repo, buka `Settings > Pages`.
2. Pilih source: `GitHub Actions`.
3. Buka `Settings > Secrets and variables > Actions > Variables`.
4. Tambahkan repository variable:

```text
API_BASE_URL=https://NAMA_SERVICE.onrender.com
```

5. Push ke branch `main` atau `master`, atau jalankan workflow manual `Deploy Frontend to GitHub Pages`.

Workflow akan deploy folder `public` dan membuat `public/config.js` saat build agar frontend memanggil backend Render.

## 3. Tes Setelah Deploy

1. Buka URL GitHub Pages:

```text
https://USERNAME.github.io/NAMA_REPO/
```

2. Pastikan status atas menjadi `Artifacts ready`.
3. Buka tab `Model`; metadata dan visualisasi harus muncul.
4. Klik prediksi; request harus masuk ke Render.

Jika variable GitHub Pages belum benar, tes override API dari URL:

```text
https://USERNAME.github.io/NAMA_REPO/?api=https://NAMA_SERVICE.onrender.com
```

## 4. Tes Lokal

Backend FastAPI lokal:

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 7860
```

Frontend bisa dites dari server static apa pun. Untuk menunjuk backend lokal tanpa edit file:

```text
http://localhost:3001/?api=http://localhost:7860
```

Mode lama Node masih ada:

```bash
npm.cmd start
```

Catatan: mode Node lama menjalankan `predict.py` lewat perintah `python`, jadi Python harus tersedia di PATH atau jalankan dengan env `PYTHON` yang sesuai.

## 5. Warm-Up Frontend

Frontend melakukan request ringan ke `/api/health` dengan delay acak saat halaman sedang aktif. Ini membantu membangunkan Render Free saat pengguna membuka dashboard dan menjaga sesi pengguna tetap responsif.

Timer warm-up berhenti saat tab/browser tidak aktif. Untuk backend yang benar-benar selalu aktif, gunakan Render paid instance.

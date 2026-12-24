# RoastCluster Lab

Aplikasi Flask end-to-end untuk segmentasi kualitas kopi Arabika dari artefak K-Means TA-09.

## Jalankan Lokal

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python app.py
```

Aplikasi tersedia di `http://127.0.0.1:5000`.

Artefak dibaca dari root workspace. Jika workspace menempatkan artefak pada subfolder `Coffee Quality_K-Means`, aplikasi akan mendeteksi otomatis. Override dapat diberikan melalui environment variable:

```powershell
$env:ARTIFACTS_DIR = "C:\Users\...\Coffee Quality_K-Means"
python app.py
```

## Endpoint

- `GET /` — dashboard SPA
- `GET /api/model-info` — metadata aman untuk UI
- `POST /api/predict` — prediksi satu sampel JSON
- `POST /api/predict-batch` — upload CSV multipart field `file`
- `GET /api/template-csv` — template CSV
- `GET /artifacts/<filename>` — whitelist enam visualisasi PNG

## Deploy ke Vercel

1. Push repository ke GitHub, lalu import repository tersebut dari **New Project** di Vercel.
2. Set **Root Directory** ke root repository (folder yang berisi `app.py`, `requirements.txt`, dan `vercel.json`).
3. Biarkan Framework Preset terdeteksi sebagai **Flask**. Jangan set build command atau output directory kustom.
4. Deploy. Vercel menggunakan `.python-version` untuk Python 3.13 dan menginstal dependency dari `requirements.txt`.

`app.py` adalah Flask entrypoint Vercel. Konfigurasi `vercel.json` menyertakan model `.pkl`, metadata, PNG, serta template yang dibaca aplikasi saat runtime. Aset frontend berada di `public/static/` agar disajikan dari CDN Vercel. Semua artefak model yang diperlukan harus tetap ikut di repository dan tidak dikecualikan oleh Git.

Setelah deploy, buka URL project dan periksa dashboard serta endpoint `/api/model-info`. Batch CSV dan galeri visualisasi menggunakan artefak yang disertakan dalam deployment. Runtime Vercel bersifat ephemeral; aplikasi ini tidak menyimpan upload atau hasil prediksi ke disk.

`Procfile` tetap disediakan untuk platform lain yang memakai Gunicorn; Vercel tidak menjalankannya.

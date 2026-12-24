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

## Deploy

Deploy sebagai aplikasi Python/Flask dan gunakan `Procfile` untuk Gunicorn:

```text
web: gunicorn app:app
```

Pastikan folder artefak dan seluruh file `*.pkl`, `model_metadata.json`, serta PNG tersedia pada paket deployment.

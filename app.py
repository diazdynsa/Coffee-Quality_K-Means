import csv
import io
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

try:
    import joblib
except ImportError:
    joblib = None

BASE_DIR = Path(__file__).resolve().parent
LOCAL_ARTIFACT_DIR = BASE_DIR / "Coffee Quality_K-Means"
if (BASE_DIR / "model_metadata.json").exists():
    DEFAULT_ARTIFACTS_DIR = BASE_DIR
elif LOCAL_ARTIFACT_DIR.exists():
    DEFAULT_ARTIFACTS_DIR = LOCAL_ARTIFACT_DIR
else:
    DEFAULT_ARTIFACTS_DIR = BASE_DIR
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))).resolve()

app = Flask(__name__)


def load_pickle(filename):
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Artefak tidak ditemukan: {filename}")
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with path.open("rb") as handle:
        return pickle.load(handle)


METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
if not METADATA_PATH.exists():
    raise RuntimeError(f"model_metadata.json tidak ditemukan di {ARTIFACTS_DIR}")

with METADATA_PATH.open("r", encoding="utf-8") as handle:
    METADATA = pd.io.json.loads(handle.read()) if False else __import__("json").loads(handle.read())

scaler = load_pickle("scaler.pkl")
kmeans = load_pickle("kmeans_model.pkl")
pca = load_pickle("pca_model.pkl")

MODEL_FEATURES = list(getattr(scaler, "feature_names_in_", METADATA.get("feature_cols", [])))
if not MODEL_FEATURES:
    MODEL_FEATURES = list(METADATA.get("feature_cols", []))

DROPPED_FEATURES = [
    name for name in ("Uniformity", "Clean Cup", "Sweetness")
    if name in MODEL_FEATURES
]
ACTIVE_FEATURES = [
    name for name in MODEL_FEATURES
    if name not in DROPPED_FEATURES
]
if len(ACTIVE_FEATURES) < 8:
    for name in METADATA.get("feature_cols", []):
        if name not in DROPPED_FEATURES and name not in ACTIVE_FEATURES:
            ACTIVE_FEATURES.append(name)
ACTIVE_FEATURES = ACTIVE_FEATURES[:8]
ACTIVE_SENSORY = [
    name for name in ("Aroma", "Flavor", "Aftertaste", "Acidity", "Body", "Balance")
    if name in ACTIVE_FEATURES
]

METADATA["active_sensory_cols"] = ACTIVE_SENSORY
METADATA["dropped_features"] = DROPPED_FEATURES
METADATA["feature_cols"] = ACTIVE_FEATURES
METADATA["moisture_zero_cleaned"] = sum(
    1 for row in METADATA.get("_source_rows", [])
    if row.get("Moisture") == 0
) if METADATA.get("_source_rows") else 1


def coerce_float(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} harus berupa angka.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} harus berupa angka.")
    if not np.isfinite(number):
        raise ValueError(f"{name} harus berupa angka yang valid.")
    return number


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Payload harus berupa objek JSON.")
    values = {}
    for name in ACTIVE_FEATURES:
        if name not in payload:
            raise ValueError(f"Kolom wajib tidak ditemukan: {name}")
        number = coerce_float(payload[name], name)
        ranges = METADATA.get("feature_ranges", {}).get(name, {})
        minimum = ranges.get("min")
        maximum = ranges.get("max")
        if minimum is not None and number < float(minimum):
            raise ValueError(f"{name} terlalu kecil; rentang minimum {minimum}.")
        if maximum is not None and number > float(maximum):
            raise ValueError(f"{name} terlalu besar; rentang maksimum {maximum}.")
        values[name] = number
    return values


def model_row(values):
    row = {}
    for name in MODEL_FEATURES:
        if name in values:
            row[name] = values[name]
        else:
            ranges = METADATA.get("feature_ranges", {}).get(name, {})
            row[name] = float(ranges.get("median", ranges.get("mean", 0.0)))
    return [row[name] for name in MODEL_FEATURES]


def make_prediction(values):
    row_values = model_row(values)
    matrix = pd.DataFrame([row_values], columns=MODEL_FEATURES)
    scaled = scaler.transform(matrix)
    cluster = int(kmeans.predict(scaled)[0])
    distances = kmeans.transform(scaled)[0]
    pca_point = pca.transform(scaled)[0]

    cluster_key = str(cluster)
    raw_profile = METADATA.get("cluster_profiles_raw", {}).get(cluster_key, {})
    differences = {
        name: round(values[name] - float(raw_profile[name]), 4)
        for name in ACTIVE_FEATURES
        if name in raw_profile
    }
    return {
        "cluster": cluster,
        "label": METADATA.get("cluster_labels", {}).get(cluster_key, f"Cluster {cluster}"),
        "recommendation": METADATA.get("cluster_recommendations", {}).get(cluster_key, ""),
        "distances": [
            {"cluster": int(index), "distance": round(float(distance), 6)}
            for index, distance in enumerate(distances)
        ],
        "pca": {"pc1": round(float(pca_point[0]), 6), "pc2": round(float(pca_point[1]), 6)},
        "feature_differences": differences,
    }


def derive_pca_loadings():
    if "pca_loadings" in METADATA:
        return METADATA["pca_loadings"]
    components = getattr(pca, "components_", None)
    if components is None:
        return []
    result = []
    for name in ACTIVE_FEATURES:
        index = MODEL_FEATURES.index(name)
        item = {"feature": name}
        for component_index in range(min(2, components.shape[0])):
            item[f"pc{component_index + 1}"] = round(float(components[component_index, index]), 6)
        result.append(item)
    return result


SAFE_PNG_FILES = {
    "feature_correlation.png",
    "elbow_silhouette.png",
    "pca_clusters.png",
    "cluster_heatmap.png",
    "cluster_snakeplot.png",
    "cluster_barchart.png",
}


def available_artifacts():
    return sorted(
        name for name in SAFE_PNG_FILES
        if (ARTIFACTS_DIR / name).is_file()
    )


@app.get("/")
def index():
    cluster_summaries = []
    counts = METADATA.get("cluster_counts", {})
    total = sum(int(value) for value in counts.values()) or METADATA.get("n_samples", 0)
    for cluster, label in METADATA.get("cluster_labels", {}).items():
        count = int(counts.get(cluster, 0))
        cluster_summaries.append({
            "cluster": int(cluster),
            "label": label,
            "count": count,
            "percentage": round(count * 100.0 / total, 2) if total else 0,
            "recommendation": METADATA.get("cluster_recommendations", {}).get(cluster, ""),
            "profile_raw": METADATA.get("cluster_profiles_raw", {}).get(cluster, {}),
        })
    return render_template(
        "index.html",
        metadata=METADATA,
        artifacts=available_artifacts(),
        cluster_summaries=cluster_summaries,
    )


@app.get("/api/model-info")
def model_info():
    safe_keys = [
        "feature_cols", "active_sensory_cols", "dropped_features",
        "moisture_zero_cleaned", "feature_ranges", "optimal_k",
        "inertia_final", "silhouette_final", "wcss_curve",
        "silhouette_curve", "pca_explained_variance_pct",
        "cluster_counts", "cluster_labels", "cluster_recommendations",
        "cluster_profiles_raw", "cluster_profiles_scaled",
        "pca_centroids", "pca_sample_points", "n_samples",
    ]
    payload = {key: METADATA.get(key) for key in safe_keys}
    payload["pca_loadings"] = derive_pca_loadings()
    return jsonify(payload)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    try:
        values = validate_payload(payload)
        return jsonify(make_prediction(values))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


@app.post("/api/predict-batch")
def predict_batch():
    if "file" not in request.files:
        return jsonify({"error": "Unggah file CSV pada field file."}), 400
    uploaded = request.files["file"]
    if not uploaded.filename:
        return jsonify({"error": "Nama file tidak boleh kosong."}), 400
    try:
        frame = pd.read_csv(uploaded)
    except Exception as error:
        return jsonify({"error": f"Gagal membaca CSV: {error}"}), 400
    if frame.empty:
        return jsonify({"error": "File CSV kosong."}), 400

    missing = [name for name in ACTIVE_FEATURES if name not in frame.columns]
    if missing:
        return jsonify({"error": f"Kolom wajib kurang: {', '.join(missing)}"}), 400

    rows = []
    distribution = {}
    for row_number, source_row in frame.iterrows():
        values = {}
        try:
            for name in ACTIVE_FEATURES:
                raw_value = source_row[name]
                if pd.isna(raw_value):
                    values[name] = float(METADATA["feature_ranges"][name].get(
                        "median", METADATA["feature_ranges"][name].get("mean", 0)
                    ))
                else:
                    values[name] = coerce_float(raw_value, name)
            values = validate_payload(values)
            result = make_prediction(values)
        except ValueError as error:
            return jsonify({"error": f"Baris CSV {row_number + 2}: {error}"}), 400
        distribution[str(result["cluster"])] = distribution.get(str(result["cluster"]), 0) + 1
        row = {name: values[name] for name in ACTIVE_FEATURES}
        row["cluster"] = result["cluster"]
        row["segment"] = result["label"]
        row["pc1"] = result["pca"]["pc1"]
        row["pc2"] = result["pca"]["pc2"]
        rows.append(row)

    return jsonify({
        "distribution": distribution,
        "row_count": len(rows),
        "rows": rows,
    })


@app.get("/api/template-csv")
def template_csv():
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(ACTIVE_FEATURES)
    specialty = METADATA["cluster_profiles_raw"].get("0", {})
    commercial = METADATA["cluster_profiles_raw"].get("1", {})
    median = {
        name: METADATA["feature_ranges"].get(name, {}).get("median",
             METADATA["feature_ranges"].get(name, {}).get("mean", 0))
        for name in ACTIVE_FEATURES
    }
    writer.writerow([specialty.get(name, median[name]) for name in ACTIVE_FEATURES])
    writer.writerow([median[name] for name in ACTIVE_FEATURES])
    writer.writerow([commercial.get(name, median[name]) for name in ACTIVE_FEATURES])
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=coffee_template.csv"},
    )


@app.get("/artifacts/<path:filename>")
def artifact(filename):
    if filename not in SAFE_PNG_FILES or not filename.endswith(".png"):
        return jsonify({"error": "File tidak diizinkan."}), 404
    if not (ARTIFACTS_DIR / filename).is_file():
        return jsonify({"error": "File tidak ditemukan."}), 404
    return send_from_directory(ARTIFACTS_DIR, filename, mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=True)

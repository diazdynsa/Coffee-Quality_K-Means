import csv
import io
import json
import os
import pickle
import re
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

app = Flask(
    __name__,
    static_folder=BASE_DIR / "public" / "static",
    static_url_path="/static",
)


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
    METADATA = json.load(handle)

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
FEATURE_ALIASES = {
    "Aroma": ["Aroma"],
    "Flavor": ["Flavor"],
    "Aftertaste": ["Aftertaste"],
    "Acidity": ["Acidity"],
    "Body": ["Body"],
    "Balance": ["Balance"],
    "Moisture": ["Moisture", "Moisture Percentage", "Moisture.Percentage", "Kadar Air"],
    "Altitude": [
        "Altitude", "altitude_mean_meters", "altitude_low_meters",
        "altitude_high_meters", "Ketinggian",
    ],
}
OPTIONAL_METADATA_COLUMNS = [
    "Country of Origin", "Variety", "Processing Method",
    "Total Cup Points", "ID", "Name",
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
        values[name] = number
    return values


def model_row(values):
    row = {}
    for name in MODEL_FEATURES:
        if name in values:
            row[name] = values[name]
        else:
            row[name] = median_for_feature(name)
    return [row[name] for name in MODEL_FEATURES]


def make_prediction(values):
    row_values = model_row(values)
    matrix = pd.DataFrame([row_values], columns=MODEL_FEATURES, dtype=float)
    if list(matrix.columns) != MODEL_FEATURES or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Input model harus berurutan tepat dan hanya berisi angka finite.")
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


def norm_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def find_column(columns, aliases, used_columns=None):
    used = used_columns or set()
    normalized_columns = [(column, norm_name(column)) for column in columns]
    normalized_aliases = [norm_name(alias) for alias in aliases]
    for alias in normalized_aliases:
        for column, normalized in normalized_columns:
            if normalized == alias and column not in used:
                return column
    for alias in normalized_aliases:
        for column, normalized in normalized_columns:
            if column not in used and alias and (alias in normalized or normalized in alias):
                return column
    return None


def _number_tokens(value, european_thousands=False):
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "unknown", "n/a", "na", "-"}:
        return []
    text = re.sub(r"(?<=\d)\s*[-–—]\s*(?=\d)", " ", text)
    tokens = re.findall(r"[-+]?\d[\d.,]*", text)
    parsed = []
    for token in tokens:
        if "," in token and "." in token:
            if token.rfind(",") > token.rfind("."):
                token = token.replace(".", "").replace(",", ".")
            else:
                token = token.replace(",", "")
        elif "," in token:
            token = token.replace(",", ".")
        elif european_thousands and re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", token):
            token = token.replace(".", "")
        try:
            parsed.append(float(token))
        except ValueError:
            continue
    return parsed


def parse_altitude_to_meters(value):
    numbers = _number_tokens(value, european_thousands=True)
    if not numbers:
        return np.nan
    text = str(value).lower()
    altitude = float(np.mean(numbers)) if len(numbers) > 1 else numbers[0]
    if re.search(r"(?:ft|feet|foot)\b", text):
        altitude *= 0.3048
    return altitude if np.isfinite(altitude) else np.nan


def parse_moisture_percent(value):
    numbers = _number_tokens(str(value).replace("%", ""))
    if not numbers:
        return np.nan, False, False
    moisture = numbers[0]
    if moisture <= 0 or moisture > 30:
        return np.nan, False, True
    if moisture <= 1.0:
        moisture *= 100.0
        if moisture > 30:
            return np.nan, True, True
        return moisture, True, False
    return moisture, False, False


def parse_sensory_value(value):
    numbers = _number_tokens(value)
    if not numbers:
        return np.nan
    score = numbers[0]
    if not np.isfinite(score) or score < 0 or score > 10:
        return np.nan
    return score


def is_training_extrapolation(feature, value):
    feature_range = METADATA.get("feature_ranges", {}).get(feature, {})
    minimum = feature_range.get("min")
    maximum = feature_range.get("max")
    return (
        (minimum is not None and value < float(minimum))
        or (maximum is not None and value > float(maximum))
    )


def read_uploaded_csv(uploaded):
    raw = uploaded.read()
    if not raw:
        raise ValueError("File CSV kosong.")
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as error:
            last_error = error
            continue
        try:
            sample = text[:8192]
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;").delimiter
            except csv.Error:
                delimiter = None
            try:
                if delimiter:
                    frame = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str)
                else:
                    frame = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
            except pd.errors.ParserError:
                frame = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
            return frame
        except (pd.errors.ParserError, UnicodeError, ValueError) as error:
            last_error = error
    raise ValueError(f"Gagal membaca CSV: {last_error}")


def resolve_column_mapping(columns, overrides):
    mapping = {}
    used = set()
    for feature in ACTIVE_FEATURES:
        column = find_column(
            columns,
            FEATURE_ALIASES.get(feature, [feature]),
            used,
        )
        if column is not None:
            mapping[feature] = column
            used.add(column)
    for feature in ACTIVE_FEATURES:
        selected = overrides.get(feature)
        if selected in columns:
            mapping[feature] = selected
    return mapping


def median_for_feature(feature):
    metadata_median = METADATA.get("feature_ranges", {}).get(feature, {}).get("median")
    if metadata_median is not None and np.isfinite(float(metadata_median)):
        return float(metadata_median)
    if feature in MODEL_FEATURES and hasattr(scaler, "mean_"):
        return float(scaler.mean_[MODEL_FEATURES.index(feature)])
    raise ValueError(f"Tidak tersedia nilai median imputasi untuk {feature}.")


def json_safe_value(value):
    if pd.isna(value):
        return ""
    if isinstance(value, np.generic):
        return value.item()
    return value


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
        frame = read_uploaded_csv(uploaded)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    empty_rows = frame.fillna("").astype(str).apply(
        lambda row: row.str.strip().eq("").all(), axis=1
    )
    frame = frame.loc[~empty_rows].reset_index(drop=True)
    if frame.empty:
        return jsonify({"error": "File CSV kosong."}), 400
    frame.columns = [str(column).strip() for column in frame.columns]
    try:
        overrides = json.loads(request.form.get("column_mapping", "{}"))
    except json.JSONDecodeError:
        return jsonify({"error": "column_mapping harus berupa JSON yang valid."}), 400
    if not isinstance(overrides, dict):
        return jsonify({"error": "column_mapping harus berupa objek JSON."}), 400
    mapping = resolve_column_mapping(list(frame.columns), overrides)
    missing = [name for name in ACTIVE_FEATURES if name not in mapping]
    if missing:
        return jsonify({
            "error": "Petakan kolom fitur yang belum terdeteksi untuk melanjutkan.",
            "missing_features": missing,
            "available_columns": list(frame.columns),
            "detected_mapping": mapping,
        }), 422

    rows = []
    distribution = {}
    imputed_rows = 0
    imputed_cells = 0
    moisture_decimal_normalized = 0
    moisture_anomalies_cleaned = 0
    outlier_altitude_handled = 0
    row_warnings = 0
    metadata_source_columns = {
        column: find_column(list(frame.columns), [column])
        for column in OPTIONAL_METADATA_COLUMNS
    }
    for row_number, source_row in frame.iterrows():
        values = {}
        row_imputed = False
        extrapolated_features = []
        altitude_outlier = False
        try:
            for name in ACTIVE_FEATURES:
                raw_value = source_row[mapping[name]]
                if name == "Moisture":
                    parsed, normalized, anomalous = parse_moisture_percent(raw_value)
                    moisture_decimal_normalized += int(normalized)
                    moisture_anomalies_cleaned += int(anomalous)
                elif name == "Altitude":
                    parsed = parse_altitude_to_meters(raw_value)
                else:
                    parsed = parse_sensory_value(raw_value)
                if name == "Altitude" and np.isfinite(parsed) and (parsed < 0 or parsed > 5000):
                    parsed = np.nan
                    altitude_outlier = True
                    outlier_altitude_handled += 1
                if not np.isfinite(parsed):
                    values[name] = median_for_feature(name)
                    imputed_cells += 1
                    row_imputed = True
                else:
                    values[name] = float(parsed)
                    if is_training_extrapolation(name, values[name]):
                        extrapolated_features.append(name)
            if row_imputed:
                imputed_rows += 1
            if extrapolated_features:
                row_warnings += 1
            values = validate_payload(values)
            result = make_prediction(values)
        except ValueError as error:
            return jsonify({"error": f"Baris CSV {row_number + 2}: {error}"}), 400
        distribution[str(result["cluster"])] = distribution.get(str(result["cluster"]), 0) + 1
        row = {
            column: json_safe_value(source_row[source_column])
            for column, source_column in metadata_source_columns.items()
            if source_column is not None
        }
        row.update(values)
        row["Cluster"] = result["cluster"]
        row["Segment_Label"] = result["label"]
        for distance in result["distances"]:
            row[f"Distance_to_Cluster_{distance['cluster']}"] = distance["distance"]
        row["PC1"] = result["pca"]["pc1"]
        row["PC2"] = result["pca"]["pc2"]
        row["Catatan_Data"] = (
            "Diimputasi/Outlier" if row_imputed or altitude_outlier
            else "Ekstrapolasi" if extrapolated_features
            else "Normal"
        )
        rows.append(row)

    return jsonify({
        "distribution": distribution,
        "row_count": len(rows),
        "rows": rows,
        "row_warnings": row_warnings,
        "imputed_cells": imputed_cells,
        "outlier_altitude_handled": outlier_altitude_handled,
        "preprocessing_summary": {
            "total_rows": len(rows),
            "imputed_rows": imputed_rows,
            "imputed_cells": imputed_cells,
            "row_warnings": row_warnings,
            "outlier_altitude_handled": outlier_altitude_handled,
            "moisture_decimal_normalized": moisture_decimal_normalized,
            "moisture_anomalies_cleaned": moisture_anomalies_cleaned,
            "detected_mapping": mapping,
        },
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

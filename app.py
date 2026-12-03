"""Research-only stroke model demonstration; not a clinical risk calculator."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
from pathlib import Path
from functools import lru_cache
from threading import Lock
import math
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
MODEL_LOCK = Lock()
CATEGORIES = {
    "gender": ("Gender", [(0,"Female"),(1,"Male"),(2,"Other")]),
    "hypertension": ("Hypertension", [(0,"No"),(1,"Yes")]),
    "heart_disease": ("Heart disease", [(0,"No"),(1,"Yes")]),
    "ever_married": ("Ever married", [(0,"No"),(1,"Yes")]),
    "work_type": ("Work type", [(0,"Private"),(1,"Self-employed"),(2,"Government job"),(3,"Children"),(4,"Never worked")]),
    "Residence_type": ("Residence type", [(0,"Rural"),(1,"Urban")]),
    "smoking_status": ("Smoking status", [(0,"Never smoked"),(1,"Formerly smoked"),(2,"Smokes"),(3,"Unknown")]),
}
NUMERIC = {
    "age": ("Age (years)", 0, 120, "0.01"),
    "avg_glucose_level": ("Average glucose level (mg/dL)", 0.01, 1000, "0.01"),
    "bmi": ("BMI (kg/m²)", 0.1, 150, "0.1"),
}
COLUMNS = ["gender","age","hypertension","heart_disease","ever_married","work_type","Residence_type","avg_glucose_level","bmi","smoking_status"]
EXAMPLE = {"gender":"1","age":"55","hypertension":"0","heart_disease":"0","ever_married":"1","work_type":"0","Residence_type":"1","avg_glucose_level":"105","bmi":"26.5","smoking_status":"0"}

def resolve_model_path():
    """Resolve a Git LFS pointer to the exact public, repository-owned model."""
    import hashlib
    import tempfile
    from urllib.request import urlopen
    path = ROOT / "stroke_model.h5"
    with path.open("rb") as f:
        header = f.read(512)
    if not header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return path
    expected_hash = "a0467019a550be0c7a11855b6a4c8eedbe02b3cc3e5e94f676d28fb038480691"
    expected_size = 137328
    pointer = header.decode("ascii")
    if f"oid sha256:{expected_hash}" not in pointer or f"size {expected_size}" not in pointer:
        raise RuntimeError("Git LFS pointer does not match the expected trained model.")
    # Fetch only the known public artifact, never a user-supplied URL.
    url = "https://media.githubusercontent.com/media/IsseHayatu/stroke-predictor/main/stroke_model.h5"
    try:
        with urlopen(url, timeout=20) as response:
            data = response.read(expected_size + 1)
    except Exception as exc:
        raise RuntimeError("Render has an LFS pointer rather than the model; download the original H5 file or configure Git LFS.") from exc
    if len(data) != expected_size or hashlib.sha256(data).hexdigest() != expected_hash:
        raise RuntimeError("Downloaded model does not match its expected size and SHA-256 checksum.")
    if not data.startswith(b"\x89HDF\r\n\x1a\n"):
        raise RuntimeError("Downloaded artifact is not an HDF5 model.")
    with tempfile.NamedTemporaryFile(prefix="stroke_model_", suffix=".h5", delete=False) as f:
        f.write(data)
        return Path(f.name)

@lru_cache(maxsize=1)
def load_artifacts():
    # Only load trusted, repository-owned artifacts, never visitor files.
    model_path = resolve_model_path()
    from tensorflow.keras.models import load_model
    try:
        model = load_model(str(model_path), compile=False)
    finally:
        if model_path != ROOT / "stroke_model.h5":
            model_path.unlink(missing_ok=True)
    with (ROOT / "scaler.pkl").open("rb") as handle:
        scaler = pickle.load(handle)
    if getattr(scaler, "n_features_in_", len(COLUMNS)) != len(COLUMNS):
        raise ValueError("Unexpected scaler feature count")
    if hasattr(scaler, "feature_names_in_") and list(scaler.feature_names_in_) != COLUMNS:
        raise ValueError("Unexpected scaler feature order")
    return model, scaler

class ModelNumericsError(ValueError):
    """Safe diagnostic message: no submitted data or filesystem details."""

def diagnose_nonfinite(model, reshaped, pred):
    bad_weights = []
    for layer in model.layers:
        for weight in layer.weights:
            arr = np.asarray(weight)
            if not np.isfinite(arr).all():
                bad_weights.append((layer.name, weight.name, int(np.isnan(arr).sum()), int(np.isinf(arr).sum())))
    if bad_weights:
        layer, weight, nan_count, inf_count = bad_weights[0]
        app.logger.error("Non-finite saved weights: %s", bad_weights)
        raise ModelNumericsError(
            f"Saved model contains invalid weights in {layer} ({weight}): "
            f"{nan_count} NaN and {inf_count} infinite values in this tensor. "
            "Restore a finite trained checkpoint or retrain; prediction blocked."
        )
    first_layer = None
    try:
        from tensorflow.keras import Model
        outputs = [layer.output for layer in model.layers]
        probe = Model(inputs=model.inputs, outputs=outputs)
        intermediate = probe(reshaped, training=False)
        if not isinstance(intermediate, (list, tuple)):
            intermediate = [intermediate]
        for layer, value in zip(model.layers, intermediate):
            if not np.isfinite(np.asarray(value)).all():
                first_layer = layer.name
                break
    except Exception:
        app.logger.exception("Could not inspect intermediate layer outputs")
    nan_count = int(np.isnan(pred).sum())
    inf_count = int(np.isinf(pred).sum())
    message = f"Model output contains {nan_count} NaN and {inf_count} infinite values; saved weights tested finite."
    if first_layer:
        message += f" First non-finite activation: {first_layer}."
    else:
        message += " First invalid activation could not be localized."
    app.logger.error("%s", message)
    raise ModelNumericsError(message + " Prediction blocked.")

def raw_model_output(model, scaled):
    """Return model outputs for one synthetic example without guessing class semantics."""
    reshaped = scaled.reshape(1, len(COLUMNS), 1)
    # A direct inference call avoids the tf.data pipeline for a single example.
    pred = np.asarray(model(reshaped, training=False))
    if pred.ndim < 1 or pred.shape[0] != 1 or pred.size == 0:
        raise ModelNumericsError(f"Invalid model output shape: {pred.shape}")
    if not np.isfinite(pred).all():
        diagnose_nonfinite(model, reshaped, pred)
    activation = getattr(getattr(model.layers[-1], "activation", None), "__name__", "unknown")
    app.logger.info("Model output shape: %s; final activation: %s", pred.shape, activation)
    return {"shape": list(pred.shape), "activation": activation,
            "values": pred.reshape(-1).astype(float).tolist()}

def page(values=None, prediction=None, error=None, status=200):
    return render_template("index.html", values=values or {}, categories=CATEGORIES,
                           numeric=NUMERIC, columns=COLUMNS, prediction=prediction, error=error), status

@app.after_request
def response_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response

@app.route("/")
def home():
    return page(EXAMPLE if request.args.get("example") == "1" else {})

@app.route("/predict", methods=["POST"])
def predict():
    values = {key: request.form.get(key, "") for key in COLUMNS}
    if request.form.get("synthetic_only") != "yes":
        return page(values, error="Confirm that you are using fictional demonstration data only.", status=400)
    data = {}
    try:
        for key, (label, options) in CATEGORIES.items():
            allowed = {str(code) for code, _ in options}
            if values[key] not in allowed:
                raise ValueError(f"Select a valid option for {label}.")
            data[key] = int(values[key])
        for key, (label, minimum, maximum, _) in NUMERIC.items():
            try:
                value = float(values[key])
            except (ValueError, TypeError):
                raise ValueError(f"Enter a number for {label}.") from None
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
            data[key] = value
    except ValueError as exc:
        return page(values, error=str(exc), status=400)
    try:
        with MODEL_LOCK:
            model, scaler = load_artifacts()
            df = pd.DataFrame([[data[col] for col in COLUMNS]], columns=COLUMNS)
            scaled = np.asarray(scaler.transform(df), dtype=np.float32)
            if scaled.shape != (1, len(COLUMNS)) or not np.isfinite(scaled).all():
                raise ValueError("Invalid scaler output")
            output = raw_model_output(model, scaled)
        return page(values, prediction=output)
    except Exception:
        app.logger.exception("Research model inference failed")
        return page(values, error="The model could not run. The site administrator should check the deployment logs and model compatibility.", status=503)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)

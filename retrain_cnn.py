"""Train a candidate CNN from the existing scaled research arrays.

Does not replace the live model. Class codes are retained as 0/1; clinical
meaning and original categorical encoders require separate verification.
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
from pathlib import Path
import hashlib
import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data.npz"
OUT = ROOT / "recovery_candidate"
OUT.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(42)

with np.load(SOURCE, allow_pickle=False) as d:
    x_train = np.asarray(d["X_train"], dtype=np.float64)
    x_val = np.asarray(d["X_val"], dtype=np.float64)
    y_train = np.asarray(d["y_train"]).reshape(-1)
    y_val = np.asarray(d["y_val"]).reshape(-1)

for x, y in [(x_train, y_train), (x_val, y_val)]:
    if x.ndim != 3 or x.shape[1:] != (10, 1) or x.shape[0] != len(y):
        raise ValueError("Unexpected data shape")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected binary labels 0/1")

# Original external validation partition is not used for model fitting,
# imputation statistics or early stopping.
x_fit, x_stop, y_fit, y_stop = train_test_split(
    x_train, y_train, test_size=0.2, stratify=y_train, random_state=42)
finite = np.where(np.isfinite(x_fit), x_fit, np.nan)
medians = np.nanmedian(finite, axis=0)
if not np.isfinite(medians).all():
    raise ValueError("At least one feature has no finite training values")

def clean(x):
    x = np.where(np.isfinite(x), x, medians).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite inputs after imputation")
    return x

x_fit, x_stop, x_eval = map(clean, (x_fit, x_stop, x_val))
weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_fit)
class_weight = {i: float(w) for i, w in enumerate(weights)}
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(10, 1)),
    tf.keras.layers.Conv1D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling1D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005, clipnorm=1.0),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
)
history = model.fit(
    x_fit, y_fit, validation_data=(x_stop, y_stop),
    batch_size=32, epochs=50, class_weight=class_weight,
    callbacks=[
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                         restore_best_weights=True),
    ],
    verbose=2,
)
if not all(np.isfinite(np.asarray(w)).all() for w in model.weights):
    raise RuntimeError("Candidate has invalid weights; do not deploy")
if not all(np.isfinite(np.asarray(v)).all() for v in history.history.values()):
    raise RuntimeError("Non-finite training history; do not deploy")

scores = np.asarray(model(x_eval, training=False)).reshape(-1)
if len(scores) != len(y_val) or not np.isfinite(scores).all():
    raise RuntimeError("Invalid evaluation output; do not deploy")
if not ((scores >= 0) & (scores <= 1)).all():
    raise RuntimeError("Invalid sigmoid range")
threshold = 0.5  # illustrative only; not a clinical threshold
labels = (scores >= threshold).astype(int)
report = {
    "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "training_partition_count": len(y_train),
    "fit_count": len(y_fit),
    "early_stopping_count": len(y_stop),
    "existing_validation_count": len(y_val),
    "missing_training_by_feature": (~np.isfinite(x_train)).sum(axis=(0,2)).tolist(),
    "missing_validation_by_feature": (~np.isfinite(x_val)).sum(axis=(0,2)).tolist(),
    "training_scaled_feature_medians": medians.reshape(-1).tolist(),
    "roc_auc": float(roc_auc_score(y_val, scores)),
    "average_precision": float(average_precision_score(y_val, scores)),
    "illustrative_threshold": threshold,
    "confusion_matrix": confusion_matrix(y_val, labels, labels=[0,1]).tolist(),
    "classification_report": classification_report(y_val, labels, labels=[0,1],
                                                    output_dict=True, zero_division=0),
    "limitations": [
        "Original arrays were already scaled; original scaler provenance, encoders and split integrity require verification.",
        "Existing validation partition is not a new independent external test set.",
        "Class-weighted sigmoid scores are not calibrated clinical stroke probabilities.",
        "Binary target semantics require confirmation from training documentation.",
        "Candidate is for fictional research demonstrations only."
    ]
}
candidate = OUT / "stroke_model_candidate.keras"
model.save(candidate)
loaded = tf.keras.models.load_model(candidate, compile=False)
reloaded = np.asarray(loaded(x_eval[:32], training=False)).reshape(-1)
np.testing.assert_allclose(reloaded, scores[:32], rtol=1e-5, atol=1e-6)
report["candidate_sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
report["reload_parity_passed"] = True
(OUT / "evaluation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("Candidate saved separately:", candidate)
print("Existing deployed model was NOT overwritten.")

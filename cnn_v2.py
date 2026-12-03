"""Lightweight NumPy inference for the trained binary PyTorch CNN v2."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

COLUMNS = ["gender","age","hypertension","heart_disease","ever_married","work_type","Residence_type","avg_glucose_level","bmi","smoking_status"]

@lru_cache(maxsize=1)
def load_bundle():
    b = json.loads(Path(__file__).with_name("stroke_cnn_v2.json").read_text())
    if b["columns"] != COLUMNS:
        raise ValueError("Incorrect feature order")
    w = {k: np.asarray(v, dtype=float) for k,v in b["weights"].items()}
    expected = {"0.weight":(4,1,3),"0.bias":(4,),"4.weight":(4,16),"4.bias":(4,),"6.weight":(1,4),"6.bias":(1,)}
    if set(w) != set(expected) or any(w[k].shape != shape or not np.isfinite(w[k]).all() for k,shape in expected.items()):
        raise ValueError("Invalid CNN weights")
    mean, scale = np.asarray(b["mean"]), np.asarray(b["scale"])
    if mean.shape != (10,) or scale.shape != (10,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid preprocessing parameters")
    model = (mean, scale, w)
    check = _infer(np.array([[1,55,0,0,1,0,1,105,26.5,0]], dtype=float), model)
    if not np.allclose(check, [0.52263779], atol=1e-6, rtol=0):
        raise ValueError("CNN reference prediction mismatch")
    return model

def _infer(x, model):
    mean, scale, w = model
    z = (x-mean)/scale
    windows = np.lib.stride_tricks.sliding_window_view(z,3,axis=1)
    h = np.maximum(np.einsum("bpk,fk->bfp",windows,w["0.weight"][:,0,:])+w["0.bias"][None,:,None],0)
    h = h.reshape(len(x),4,4,2).max(axis=-1).reshape(len(x),16)
    h = np.maximum(h @ w["4.weight"].T+w["4.bias"],0)
    logits = h @ w["6.weight"].T+w["6.bias"]
    return (1/(1+np.exp(-np.clip(logits,-709,709)))).ravel()

def predict_example(data):
    x = np.array([[data[c] for c in COLUMNS]],dtype=float)
    if x.shape != (1,10) or not np.isfinite(x).all():
        raise ValueError("All ten input values must be finite")
    score = float(_infer(x,load_bundle())[0])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid CNN score")
    return {"version":"cnn-v2","shape":[1,1],"activation":"sigmoid","values":[score]}

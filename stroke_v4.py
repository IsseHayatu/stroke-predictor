"""Portable trained LightGBM v4 inference, no tree-training dependencies."""
import base64
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from stroke_v3 import EXAMPLE, LABELS

BASELINE={**EXAMPLE,"age":40.0,"avg_glucose_level":100.0,"bmi":25.0}
def sigmoid(x):
    return 1.0/(1.0+np.exp(-np.clip(x,-709,709)))

@lru_cache(maxsize=2)
def decode(packed,checksum):
    raw=zlib.decompress(base64.b64decode(packed,validate=True))
    if hashlib.sha256(raw).hexdigest()!=checksum:
        raise ValueError("Model checksum mismatch")
    ns,nl,nt=struct.unpack_from("<HHH",raw)
    offset=6
    features=list(raw[offset:offset+ns]);offset+=ns
    thresholds=struct.unpack_from("<"+"d"*ns,raw,offset);offset+=8*ns
    leaves=struct.unpack_from("<"+"f"*nl,raw,offset);offset+=4*nl
    tags=iter(raw[offset:]);leaf_iter=iter(leaves)
    def read():
        k=next(tags)
        if k==0:return (next(leaf_iter),)
        return (features[k-1],thresholds[k-1],read(),read())
    trees=tuple(read() for _ in range(nt))
    if next(tags,None) is not None or next(leaf_iter,None) is not None or nt!=65:
        raise ValueError("Invalid tree data")
    return trees

def transform(data,b):
    m=b["model"];z=[];groups=[]
    for i,k in enumerate(m["num"]):
        v=float(data[k]);lo,hi=b["ranges"][k]
        if not math.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f"{LABELS[k]} must be within {lo:g}–{hi:g} for this fictional demonstration.")
        z.append((v-m["mean"][i])/m["scale"][i]);groups.append(k)
    for k,options in zip(m["cat"],m["categories"]):
        if data[k] not in options:raise ValueError("Unknown category: "+LABELS[k])
        for v in options:
            z.append(float(data[k]==v));groups.append(k)
    return np.array(z,dtype=float),groups

def logits(z,b):
    m=b["model"];trees=decode(m["packed"],m["sha256"])
    def evaluate(n):
        if len(n)==1:return n[0]
        return np.where(z[:,n[0]]<=n[1],evaluate(n[2]),evaluate(n[3]))
    raw=sum(evaluate(t) for t in trees)
    # Match the logit clipping used for fitting sigmoid calibration.
    raw=np.clip(raw,math.log(1e-7/(1-1e-7)),math.log((1-1e-7)/1e-7))
    a,k=b["calibration"];out=a+k*raw
    if not np.isfinite(out).all():raise ValueError("Invalid model score")
    return out

def infer(data,b):
    z,groups=transform(data,b);reference,_=transform(BASELINE,b)
    names=list(LABELS);n=len(names);count=1<<n
    # Exact baseline Shapley contributions for ten original input groups.
    # Each coalition replaces absent features with one explicit fictional reference.
    indices=np.array([names.index(g) for g in groups])
    masks=np.arange(count,dtype=np.int64)
    active=(masks[:,None] & (1<<indices[None,:]))!=0
    coalition=np.where(active,z[None,:],reference[None,:])
    values=logits(coalition,b)
    contributions={}
    for j,name in enumerate(names):
        base=masks[(masks & (1<<j))==0]
        weights=np.array([1.0/(n*math.comb(n-1,int(v).bit_count())) for v in base])
        contributions[name]=float(np.dot(weights,values[base|(1<<j)]-values[base]))
    final=float(values[-1]);start=float(values[0])
    if not math.isclose(start+sum(contributions.values()),final,abs_tol=1e-8):
        raise ValueError("Explanation consistency test failed")
    return {"score":float(sigmoid(final)),"threshold":b["threshold"],"base_logit":start,"logit":final,"contributions":contributions}

@lru_cache(maxsize=1)
def load_bundle():
    b=json.loads(Path(__file__).with_name("stroke_v4.json").read_text())
    z,_=transform(EXAMPLE,b)
    if not math.isclose(float(sigmoid(logits(z[None,:],b)[0])),b["reference"],abs_tol=1e-7):
        raise ValueError("Model reference check failed")
    return b

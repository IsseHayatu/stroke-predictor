"""StrokeAI v3: lightweight inference and exact additive model explanations."""
import json
import math
from pathlib import Path
from functools import lru_cache
import numpy as np

EXAMPLE={"gender":"Male","hypertension":0,"heart_disease":0,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","smoking_status":"never smoked","age":55.0,"avg_glucose_level":105.0,"bmi":26.5}
LABELS={"age":"Age","avg_glucose_level":"Average glucose","bmi":"BMI","gender":"Gender","hypertension":"Hypertension","heart_disease":"Heart disease","ever_married":"Ever married","work_type":"Work type","Residence_type":"Residence","smoking_status":"Smoking status"}

def sigmoid(x):
    return 1.0/(1.0+math.exp(-max(-709,min(709,float(x)))))

def infer(data,b):
    m=b["model"]
    z=[];groups=[]
    for i,k in enumerate(m["num"]):
        v=float(data[k]);lo,hi=b["ranges"][k]
        if not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{LABELS[k]} must be within the observed development-data range ({lo:g}–{hi:g}) for this fictional demonstration.")
        z.append((v-m["mean"][i])/m["scale"][i]);groups.append(k)
    for k,options in zip(m["cat"],m["categories"]):
        if data[k] not in options:
            raise ValueError("Unknown category: "+LABELS[k])
        for v in options:
            z.append(float(data[k]==v));groups.append(k)
    w=np.asarray(m["coef"],dtype=float);z=np.asarray(z,dtype=float);bg=np.asarray(m["background"],dtype=float)
    if z.shape!=w.shape or bg.shape!=w.shape or not np.isfinite(w).all() or not np.isfinite(bg).all():
        raise ValueError("Invalid exported model")
    a,k=b["calibration"];logit=a+k*(m["intercept"]+float(z@w))
    base=a+k*(m["intercept"]+float(bg@w))
    parts={name:0.0 for name in LABELS}
    for name,value in zip(groups,k*w*(z-bg)):
        parts[name]+=float(value)
    if not math.isclose(base+sum(parts.values()),logit,abs_tol=1e-9):
        raise ValueError("Explanation consistency check failed")
    return {"score":sigmoid(logit),"threshold":b["threshold"],"base_logit":base,"logit":logit,"contributions":parts}

@lru_cache(maxsize=1)
def load_bundle():
    b=json.loads(Path(__file__).with_name("stroke_v3.json").read_text())
    if not math.isclose(infer(EXAMPLE,b)["score"],b["reference"],abs_tol=1e-8):
        raise ValueError("Exported model reference test failed")
    return b

"""Reproduce CNN v2 from a local authorized CSV; never commits raw records."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, precision_score, recall_score, f1_score

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("candidate_cnn_v2.json"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    d=pd.read_csv(args.csv)
    columns=["gender","age","hypertension","heart_disease","ever_married","work_type","Residence_type","avg_glucose_level","bmi","smoking_status"]
    maps={"gender":{"Female":0,"Male":1,"Other":2},"ever_married":{"No":0,"Yes":1},"work_type":{"Private":0,"Self-employed":1,"Govt_job":2,"children":3,"Never_worked":4},"Residence_type":{"Rural":0,"Urban":1},"smoking_status":{"never smoked":0,"formerly smoked":1,"smokes":2,"Unknown":3}}
    X=d[columns].copy()
    for c,m in maps.items():
        if not X[c].dropna().isin(m).all():
            raise ValueError("Unknown category in "+c)
        X[c]=X[c].map(m)
    y=d.stroke.to_numpy()
    if not np.array_equal(np.unique(y), [0,1]):
        raise ValueError("Expected binary labels")
    tr,tmp=train_test_split(np.arange(len(d)),test_size=.4,stratify=y,random_state=42)
    va,te=train_test_split(tmp,test_size=.5,stratify=y[tmp],random_state=42)
    med=X.iloc[tr].median()
    Xf=X.fillna(med).to_numpy()
    sc=StandardScaler().fit(Xf[tr])
    z=sc.transform(Xf).astype("float32")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite inputs")
    torch.manual_seed(42)
    net=nn.Sequential(nn.Conv1d(1,4,3),nn.ReLU(),nn.MaxPool1d(2),nn.Flatten(),nn.Linear(16,4),nn.ReLU(),nn.Linear(4,1))
    opt=torch.optim.Adam(net.parameters(),lr=.002,weight_decay=.001)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(tr)-y[tr].sum())/y[tr].sum()],dtype=torch.float32))
    xt=torch.tensor(z[:,None,:])
    yt=torch.tensor(y,dtype=torch.float32).reshape(-1,1)
    best=-1
    bestep=0
    state=None
    for epoch in range(100):
        net.train()
        for batch in torch.randperm(len(tr)).split(64):
            i=tr[batch.numpy()]
            opt.zero_grad()
            loss=lossf(net(xt[i]),yt[i])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            opt.step()
        net.eval()
        with torch.no_grad():
            v=net(xt[va]).sigmoid().numpy().ravel()
        ap=average_precision_score(y[va],v)
        if ap>best+1e-6:
            best=ap
            bestep=epoch+1
            state={k:w.detach().clone() for k,w in net.state_dict().items()}
        if epoch+1-bestep>=12:
            break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        scores=net(xt[te]).sigmoid().numpy().ravel()
    baseline=LogisticRegression(class_weight="balanced",max_iter=1000).fit(z[tr],y[tr])
    ls=baseline.predict_proba(z[te])[:,1]
    def met(s):
        return dict(roc_auc=roc_auc_score(y[te],s),average_precision=average_precision_score(y[te],s),confusion=confusion_matrix(y[te],s>=.5).tolist(),precision=precision_score(y[te],s>=.5,zero_division=0),recall=recall_score(y[te],s>=.5),f1=f1_score(y[te],s>=.5))
    bundle=dict(columns=columns,maps=maps,impute=med.tolist(),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),weights={k:v.detach().numpy().round(8).tolist() for k,v in net.state_dict().items()},metrics=dict(cnn=met(scores),logistic_baseline=met(ls),train=len(tr),validation=len(va),test=len(te),test_positive=int(y[te].sum()),best_epoch=bestep,seed=42))
    if not all(np.isfinite(v.detach().numpy()).all() for v in net.parameters()):
        raise RuntimeError("Invalid weights")
    def tidy(x):
        if isinstance(x,float):return round(x,8)
        if isinstance(x,list):return [tidy(i) for i in x]
        if isinstance(x,dict):return {k:tidy(v) for k,v in x.items()}
        return x
    args.output.write_text(json.dumps(tidy(bundle),indent=2)+"\n")
    print(json.dumps(bundle["metrics"],indent=2))
    print("Candidate only. Review metrics and update deployment reference test before replacing a published model.")

if __name__=="__main__":
    main()

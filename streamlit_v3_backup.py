"""StrokeAI Analytics v3 — fictional research demonstrations only."""
import json
import logging
import pandas as pd
import streamlit as st
import altair as alt
from stroke_v3 import load_bundle, infer, EXAMPLE, LABELS

st.set_page_config(page_title="StrokeAI Analytics",page_icon="🧠",layout="wide")
st.title("StrokeAI Analytics")
st.caption("Version 3.0 · Research and educational prototype · Python / Streamlit")
st.warning("Fictional inputs only. This retrospective research model is not a validated clinical stroke-risk calculator. Do not enter real medical information or use scores for diagnosis, treatment, or personal medical decisions.")
try:
    b=load_bundle()
except Exception:
    logging.exception("StrokeAI v3 artifact verification failed")
    st.error("Model artifact verification failed. Contact the site administrator.")
    st.stop()
d=b["dataset"];m=b["test"];sel=b["selected"]
with st.sidebar:
    st.header("Research workspace")
    page=st.radio("Navigation",["Overview","Prediction & explanations","Model performance","Algorithm comparison","Validation audit","Dataset & methodology","Health education & reports"],label_visibility="collapsed")
    st.divider()
    st.caption("Selected model")
    st.write("**Logistic regression**")
    st.caption("Five-fold CV • sigmoid recalibration • fictional data only")
    st.caption("No clinical deployment or external validation.")

def metrics():
    cols=st.columns(4)
    for c,(label,value) in zip(cols,[("ROC-AUC",f"{m['roc_auc']:.3f}"),("Average precision",f"{m['ap']:.3f}"),("Recall",f"{m['recall']:.1%}"),("Precision",f"{m['precision']:.1%}")]):
        c.metric(label,value)

def confusion():
    st.subheader("Confusion matrix")
    tn,fp=m["cm"][0];fn,tp=m["cm"][1]
    st.dataframe(pd.DataFrame([[tn,fp],[fn,tp]],index=["Actual 0","Actual 1"],columns=["Predicted 0","Predicted 1"]),use_container_width=True)
    st.caption(f"{tp} of {tp+fn} positive labels identified; {fp} false positives and {fn} false negatives.")

def comparison():
    frame=pd.DataFrame(b["cv"])
    frame["Weighting"]=frame.weighted.map({True:"Balanced",False:"None"})
    best=frame.sort_values("ap",ascending=False).drop_duplicates("name")
    chart=alt.Chart(best).mark_bar(color="#2ea7b0",cornerRadiusEnd=4).encode(x=alt.X("ap:Q",title="Mean five-fold average precision",scale=alt.Scale(domain=[0,.25])),y=alt.Y("name:N",sort="-x",title=None),tooltip=["name","Weighting",alt.Tooltip("ap",format=".4f"),alt.Tooltip("auc",format=".4f")])
    st.altair_chart(chart,use_container_width=True)
    st.dataframe(frame[["name","Weighting","ap","ap_sd","auc","auc_sd"]].rename(columns={"name":"Algorithm","ap":"Mean AP","ap_sd":"AP fold SD","auc":"Mean ROC-AUC","auc_sd":"AUC fold SD"}).round(4),hide_index=True,use_container_width=True)
    st.info(b["selection_rule"]+" LightGBM has the highest mean AP; logistic regression is selected under this simplicity rule. No claim of statistically significant superiority.")
    st.caption("Fold SD describes variation across folds, not a confidence interval. Limited class-weighting comparison; no exhaustive hyperparameter search.")

def curve(key,xlabel,ylabel,diagonal=False):
    points=pd.DataFrame(b["curves"][key],columns=["x","y"])
    points["order"]=range(len(points))
    chart=alt.Chart(points).mark_line(point=True,color="#2ea7b0").encode(x=alt.X("x:Q",title=xlabel,scale=alt.Scale(domain=[0,1])),y=alt.Y("y:Q",title=ylabel,scale=alt.Scale(domain=[0,1])),order="order:Q",tooltip=[alt.Tooltip("x:Q",format=".3f"),alt.Tooltip("y:Q",format=".3f")])
    if diagonal:
        diag=alt.Chart(pd.DataFrame({"x":[0,1],"y":[0,1]})).mark_line(strokeDash=[5,5],color="#999999").encode(x="x:Q",y="y:Q")
        chart=diag+chart
    st.altair_chart(chart,use_container_width=True)
    st.caption("Display uses sampled points; metrics were calculated using the complete held-out scores." if key!="calibration" else "Eight equal-frequency bins; the dashed line represents ideal agreement.")

def education(data=None):
    st.subheader("General stroke prevention education")
    if data:
        if data.get("hypertension")==1:st.write("• Blood pressure: discuss monitoring and treatment with a healthcare professional.")
        if data.get("heart_disease")==1:st.write("• Heart disease: follow professional advice and recommended reviews.")
        if data.get("smoking_status")=="smokes":st.write("• Smoking: seek professional support to stop.")
    st.write("• Eat a balanced diet, stay physically active as appropriate, avoid tobacco, and discuss blood pressure, blood sugar and cholesterol checks with a healthcare professional.")
    st.write("These general suggestions apply regardless of the model output. They are not individualized medical advice.")
    st.markdown("[CDC — Stroke prevention](https://www.cdc.gov/stroke/prevention/)")
    st.warning("Sudden facial drooping, arm weakness or speech difficulty requires immediate emergency medical help, regardless of any model score.")

def evaluation_report():
    return {k:v for k,v in b.items() if k!="model"}

if page=="Overview":
    st.subheader("Research overview")
    c=st.columns(4)
    for col,(label,value) in zip(c,[("Dataset records",f"{d['rows']:,}"),("Algorithms compared",6),("Validation folds",5),("Test records",f"{d['test']:,}")]):
        col.metric(label,value)
    st.subheader("Selected model · held-out evaluation")
    metrics()
    st.info("LightGBM ranked first by mean average precision. Logistic regression was chosen within a 0.02 AP tolerance for simplicity and explainability.")
    confusion()
    st.caption("Retrospective dataset with 249 positive labels. The model is not a forecast of future stroke, and its clinical usefulness is not established.")
elif page=="Prediction & explanations":
    st.subheader("Screen a fictional example")
    st.caption("The model predicts the dataset's recorded binary stroke label, not future medical events.")
    keys=["gender","hypertension","heart_disease","ever_married","work_type","Residence_type","smoking_status","age","avg_glucose_level","bmi"]
    display={"gender":"Gender","hypertension":"Hypertension","heart_disease":"Heart disease","ever_married":"Ever married","work_type":"Work type","Residence_type":"Residence type","smoking_status":"Smoking status","age":"Age (years)","avg_glucose_level":"Average glucose (mg/dL)","bmi":"BMI (kg/m²)"}
    choices=dict(zip(b["model"]["cat"],b["model"]["categories"]))
    def fill_example():
        for k,v in EXAMPLE.items():st.session_state["v3_"+k]=v
        st.session_state["v3_confirm"]=False
        st.session_state.pop("v3_result",None)
        st.session_state.pop("v3_error",None)
    def reset():
        for k in keys:st.session_state["v3_"+k]=None
        st.session_state["v3_confirm"]=False
        st.session_state.pop("v3_result",None)
        st.session_state.pop("v3_error",None)
    left,right=st.columns(2)
    left.button("Load fictional example",on_click=fill_example,use_container_width=True)
    right.button("Reset form",on_click=reset,use_container_width=True)
    with st.form("v3_prediction",enter_to_submit=False):
        data={}
        for i in range(0,len(keys),2):
            for col,k in zip(st.columns(2),keys[i:i+2]):
                with col:
                    if k in choices:
                        def fmt(v,key=k):
                            return ("Yes" if v else "No") if key in ["hypertension","heart_disease"] else str(v).replace("_"," ").capitalize()
                        data[k]=st.selectbox(display[k],choices[k],index=None,format_func=fmt,placeholder="Select",key="v3_"+k)
                    else:
                        lo,hi=b["ranges"][k]
                        data[k]=st.number_input(display[k],min_value=float(lo),max_value=float(hi),value=None,step=.01,format="%.2f",key="v3_"+k)
                        st.caption(f"Observed development range: {lo:g}–{hi:g}")
        confirmed=st.checkbox("I confirm these inputs are fictional.",key="v3_confirm")
        submitted=st.form_submit_button("Run model demonstration",type="primary",use_container_width=True)
    if submitted:
        st.session_state.pop("v3_result",None);st.session_state.pop("v3_error",None)
        if not confirmed or any(v is None for v in data.values()):
            st.session_state["v3_error"]="Complete all ten inputs and confirm that they are fictional."
        else:
            try:st.session_state["v3_result"]={"output":infer(data,b),"inputs":dict(data)}
            except ValueError as e:st.session_state["v3_error"]=str(e)
            except Exception:
                logging.exception("StrokeAI inference failed")
                st.session_state["v3_error"]="Model inference failed. Contact the site administrator."
    if "v3_error" in st.session_state:st.error(st.session_state["v3_error"])
    if "v3_result" in st.session_state:
        st.divider()
        result=st.session_state["v3_result"];out=result["output"];score=out["score"];threshold=out["threshold"]
        st.subheader("Research demonstration output")
        a,c=st.columns(2);a.metric("Recalibrated model score",f"{score:.4f}");c.metric("Research threshold",f"{threshold:.4f}")
        st.progress(score)
        if score>=threshold:st.warning("This fictional example is above the research threshold. It is not a diagnosis or a recommendation for treatment.")
        else:st.success("Good news for this fictional example: the score is below the research threshold. This is not proof of good health or absence of risk.")
        st.caption("Recalibrated on development predictions; not a validated personal risk probability. Threshold chosen to target at least 75% recall in development, not for clinical decisions.")
        st.subheader("Why did the model give this score?")
        contrib=pd.DataFrame({"Feature":[LABELS[k] for k in out["contributions"]],"Contribution":list(out["contributions"].values())})
        chart=alt.Chart(contrib).mark_bar().encode(x=alt.X("Contribution:Q",title="Contribution to recalibrated log-odds"),y=alt.Y("Feature:N",sort="-x",title=None),color=alt.condition("datum.Contribution >= 0",alt.value("#e19b53"),alt.value("#2ea7b0")),tooltip=["Feature",alt.Tooltip("Contribution:Q",format=".3f")])
        st.altair_chart(chart,use_container_width=True)
        st.caption("Exact grouped linear additive contributions relative to the development mean (interventional linear SHAP on the log-odds scale). They explain the model, not causal or clinical effects; correlations are not modeled.")
        education(result["inputs"])
        report={"model":"StrokeAI v3 logistic regression","fictional_example":True,"score":score,"research_threshold":threshold,"classification":"above" if score>=threshold else "below","contributions":out["contributions"],"notice":"Research demonstration only; not clinical advice."}
        st.download_button("Download fictional result (JSON)",json.dumps(report,indent=2),"strokeai_example.json","application/json")
elif page=="Model performance":
    st.subheader("Held-out test evaluation")
    metrics()
    c=st.columns(3)
    c[0].metric("F1-score",f"{m['f1']:.3f}");c[1].metric("Brier score",f"{m['brier']:.4f}");c[2].metric("Accuracy",f"{m['accuracy']:.1%}")
    st.write(f"Stratified bootstrap 95% intervals (500 resamples): ROC-AUC {b['bootstrap_ci']['roc_auc'][0]:.3f}–{b['bootstrap_ci']['roc_auc'][1]:.3f}; AP {b['bootstrap_ci']['ap'][0]:.3f}–{b['bootstrap_ci']['ap'][1]:.3f}. Conditional on the fitted model and this test set.")
    confusion()
    x,y=st.columns(2)
    with x:
        st.subheader("ROC curve");curve("roc","False-positive rate","True-positive rate",True)
    with y:
        st.subheader("Precision–recall curve");curve("pr","Recall","Precision")
    st.subheader("Calibration")
    curve("calibration","Mean predicted score","Observed positive fraction",True)
    st.write(f"Brier score: before recalibration {b['uncalibrated_brier']:.4f}; after {m['brier']:.4f}; development-prevalence baseline {b['prevalence_brier']:.4f}. Lower is better.")
    st.warning("Low precision and lack of independent validation prevent clinical use. Calibration on this dataset does not establish real-world risk accuracy.")
elif page=="Algorithm comparison":
    st.subheader("Six-model comparison")
    comparison()
elif page=="Validation audit":
    from pathlib import Path
    st.subheader("Additional model evaluation · nested cross-validation")
    st.caption("Development records only: 4,088. The previously held-out 1,022 records were not used for this tuning audit.")
    try:
        audit=json.loads(Path(__file__).with_name("v3_audit_results.json").read_text())
    except (OSError,ValueError):
        st.error("Validation audit artifact could not be loaded.")
        st.stop()
    c=st.columns(3)
    c[0].metric("Outer folds",audit["outer_folds"])
    c[1].metric("Inner folds",audit["inner_folds"])
    c[2].metric("Configurations tested",audit["candidates"])
    st.info(audit["decision"])
    avg=audit["mean_fold"]
    rows=[]
    for key,label in [("auc","ROC-AUC"),("ap","Average precision"),("precision","Precision"),("recall","Recall"),("f1","F1-score"),("brier","Brier score (lower is better)")]:
        rows.append({"Metric":label,"Current logistic regression":avg["baseline"][key],"Nested tuning procedure":avg["tuned"][key]})
    st.subheader("Mean outer-fold performance")
    st.dataframe(pd.DataFrame(rows).round(4),hide_index=True,use_container_width=True)
    st.subheader("Individual fold results")
    frame=pd.DataFrame(audit["folds"])
    view=st.selectbox("Fold metric",["AP","ROC-AUC","precision","recall","F1"])
    chart_data=frame[["Fold","V3 "+view,"Tuned "+view]].melt(id_vars="Fold",var_name="Model",value_name="Score")
    chart=alt.Chart(chart_data).mark_bar().encode(x=alt.X("Fold:O",title="Outer validation fold"),xOffset="Model:N",y=alt.Y("Score:Q",scale=alt.Scale(zero=True)),color="Model:N",tooltip=["Fold","Model",alt.Tooltip("Score:Q",format=".4f")])
    st.altair_chart(chart,use_container_width=True)
    st.dataframe(frame.round(4),hide_index=True,use_container_width=True)
    lo,hi=audit["paired_ap_difference_ci_descriptive"]
    st.write(f"Paired descriptive bootstrap interval for pooled out-of-fold AP difference (tuned minus current): {lo:.4f} to {hi:.4f}.")
    st.caption("The interval includes zero; the bootstrap is conditional on existing predictions and does not capture model-fitting dependence.")
    st.write(audit["method"])
    st.warning("The audit uses the same retrospective development dataset. Neither model has independent external or prospective clinical validation. These results do not establish clinical usefulness.")
    st.download_button("Download audit results (JSON)",json.dumps(audit,indent=2),"strokeai_v3_audit.json","application/json")
    st.download_button("Download individual fold results (CSV)",frame.to_csv(index=False),"strokeai_v3_fold_results.csv","text/csv")
elif page=="Dataset & methodology":
    st.subheader("Dataset and research methodology")
    st.write(f"{d['rows']:,} records, {d['positive']} positive stroke labels, {d['missing_bmi']} missing BMI values; ten predictors, ID excluded.")
    st.dataframe(pd.DataFrame({"Partition":["Development","Held-out test"],"Records":[d["development"],d["test"]]}),hide_index=True,use_container_width=True)
    st.write("Stratified 80/20 split (seed 42). Five-fold CV in development compared six algorithms, each with and without balanced class weighting. Median imputation, scaling and one-hot encoding fitted within each training fold. Selected model refitted on all development records. Sigmoid recalibration and research threshold estimated from out-of-fold development scores; test labels were not used for these steps.")
    st.write("The selected threshold maximizes precision among development thresholds achieving at least 75% recall. This is an illustrative research rule, not a clinical decision threshold.")
    st.write("Linear additive explanations are computed from the exported coefficients and development feature means, avoiding a heavy SHAP dependency.")
    st.warning(b["limitations"]+" No verified time horizon, external validation, prospective study or subgroup fairness assessment. The same dataset has been examined in earlier project versions.")
    st.markdown("[Source repository](https://github.com/IsseHayatu/stroke-predictor)")
else:
    education()
    st.divider()
    st.subheader("Download research evaluation")
    st.download_button("Download evaluation report (JSON)",json.dumps(evaluation_report(),indent=2),"strokeai_v3_evaluation.json","application/json")
    st.download_button("Download algorithm comparison (CSV)",pd.DataFrame(b["cv"]).to_csv(index=False),"strokeai_v3_comparison.csv","text/csv")
    st.caption("Only aggregate metrics and fictional-result downloads are provided. Raw patient records are not displayed or required at runtime.")

st.divider()
st.caption("StrokeAI Analytics v3 • Educational prototype • No clinical validation")

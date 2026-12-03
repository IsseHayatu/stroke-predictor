"""StrokeAI Analytics v4 — fictional research demonstrations only."""
import json
import logging
import pandas as pd
import streamlit as st
import altair as alt
from stroke_v4 import load_bundle, infer, EXAMPLE, LABELS, BASELINE

st.set_page_config(page_title="StrokeAI Analytics",page_icon="🧠",layout="wide")
st.title("StrokeAI Analytics")
st.caption("Version 4.0 · Research and educational prototype · Python / Streamlit")
st.warning("Fictional inputs only. This retrospective research model is not a validated clinical stroke-risk calculator. Do not enter real medical information or use scores for diagnosis, treatment, or personal medical decisions.")
try:
    b=load_bundle()
except Exception:
    logging.exception("StrokeAI v4 artifact verification failed")
    st.error("Model artifact verification failed. Contact the site administrator.")
    st.stop()
d=b["dataset"];m=b["test"];sel=b["selected"]
with st.sidebar:
    st.header("Research workspace")
    page=st.radio("Navigation",["Overview","Prediction & explanations","Model performance","Algorithm comparison","Validation audit","Dataset & methodology","Health education & reports"],label_visibility="collapsed")
    st.divider()
    st.caption("Selected model")
    st.write("**LightGBM**")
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
    st.info(b["selection_rule"]+" LightGBM has the highest mean AP and is selected. No claim of statistically significant superiority.")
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
    st.info("LightGBM ranked first by mean average precision; its gain over logistic regression exceeds the 0.01 absolute AP simplicity tolerance.")
    confusion()
    st.caption("Retrospective dataset with 783 positive labels. The model is not a forecast of future stroke, and its clinical usefulness is not established.")
elif page=="Prediction & explanations":
    st.subheader("Screen a fictional example")
    st.caption("The model predicts the dataset's recorded binary stroke label, not future medical events.")
    keys=["gender","hypertension","heart_disease","ever_married","work_type","Residence_type","smoking_status","age","avg_glucose_level","bmi"]
    display={"gender":"Gender","hypertension":"Hypertension","heart_disease":"Heart disease","ever_married":"Ever married","work_type":"Work type","Residence_type":"Residence type","smoking_status":"Smoking status","age":"Age (years)","avg_glucose_level":"Average glucose (mg/dL)","bmi":"BMI (kg/m²)"}
    choices=dict(zip(b["model"]["cat"],b["model"]["categories"]))
    def fill_example():
        for k,v in EXAMPLE.items():st.session_state["v4_"+k]=v
        st.session_state["v4_confirm"]=False
        st.session_state.pop("v4_result",None)
        st.session_state.pop("v4_error",None)
    def reset():
        for k in keys:st.session_state["v4_"+k]=None
        st.session_state["v4_confirm"]=False
        st.session_state.pop("v4_result",None)
        st.session_state.pop("v4_error",None)
    left,right=st.columns(2)
    left.button("Load fictional example",on_click=fill_example,use_container_width=True)
    right.button("Reset form",on_click=reset,use_container_width=True)
    with st.form("v4_prediction",enter_to_submit=False):
        data={}
        for i in range(0,len(keys),2):
            for col,k in zip(st.columns(2),keys[i:i+2]):
                with col:
                    if k in choices:
                        def fmt(v,key=k):
                            return ("Yes" if v else "No") if key in ["hypertension","heart_disease"] else str(v).replace("_"," ").capitalize()
                        data[k]=st.selectbox(display[k],choices[k],index=None,format_func=fmt,placeholder="Select",key="v4_"+k)
                    else:
                        lo,hi=b["ranges"][k]
                        data[k]=st.number_input(display[k],min_value=float(lo),max_value=float(hi),value=None,step=.01,format="%.2f",key="v4_"+k)
                        st.caption(f"Observed development range: {lo:g}–{hi:g}")
        confirmed=st.checkbox("I confirm these inputs are fictional.",key="v4_confirm")
        submitted=st.form_submit_button("Run model demonstration",type="primary",use_container_width=True)
    if submitted:
        st.session_state.pop("v4_result",None);st.session_state.pop("v4_error",None)
        if not confirmed or any(v is None for v in data.values()):
            st.session_state["v4_error"]="Complete all ten inputs and confirm that they are fictional."
        else:
            try:st.session_state["v4_result"]={"output":infer(data,b),"inputs":dict(data)}
            except ValueError as e:st.session_state["v4_error"]=str(e)
            except Exception:
                logging.exception("StrokeAI inference failed")
                st.session_state["v4_error"]="Model inference failed. Contact the site administrator."
    if "v4_error" in st.session_state:st.error(st.session_state["v4_error"])
    if "v4_result" in st.session_state:
        st.divider()
        result=st.session_state["v4_result"];out=result["output"];score=out["score"];threshold=out["threshold"]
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
        st.caption("Exact grouped Shapley contributions on the recalibrated log-odds scale relative to one explicitly fictional reference example (age 40, glucose 100, BMI 25, other fields as in the default example). This is single-reference explanation, not population-background TreeSHAP or causal evidence.")
        education(result["inputs"])
        report={"model":"StrokeAI v4 LightGBM","fictional_example":True,"score":score,"research_threshold":threshold,"classification":"above" if score>=threshold else "below","contributions":out["contributions"],"notice":"Research demonstration only; not clinical advice."}
        st.download_button("Download fictional result (JSON)",json.dumps(report,indent=2),"strokeai_example.json","application/json")
elif page=="Model performance":
    st.subheader("Held-out test evaluation")
    metrics()
    c=st.columns(3)
    c[0].metric("F1-score",f"{m['f1']:.3f}");c[1].metric("Brier score",f"{m['brier']:.4f}");c[2].metric("Accuracy",f"{m['accuracy']:.1%}")
    st.write(f"Stratified bootstrap 95% intervals (300 resamples): ROC-AUC {b['bootstrap_ci']['roc_auc'][0]:.3f}–{b['bootstrap_ci']['roc_auc'][1]:.3f}; AP {b['bootstrap_ci']['ap'][0]:.3f}–{b['bootstrap_ci']['ap'][1]:.3f}. Conditional on the fitted model and this test set.")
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
    st.subheader("Five-fold validation and threshold audit")
    st.caption("34,720 development records; 8,680 additional held-out records. Six algorithms, 12 configurations.")
    configs={r["name"]+(" · balanced" if r["weighted"] else " · unweighted"):r for r in b["cv"]}
    chosen=st.selectbox("Model configuration",list(configs),index=list(configs).index("LightGBM · balanced"))
    folds=pd.DataFrame(configs[chosen]["folds"])
    st.dataframe(folds.round(5),hide_index=True,use_container_width=True)
    chart=alt.Chart(folds.melt(id_vars="fold",value_vars=["ap","auc"],var_name="Metric",value_name="Score")).mark_bar().encode(x="fold:O",xOffset="Metric:N",y="Score:Q",color="Metric:N",tooltip=["fold","Metric",alt.Tooltip("Score:Q",format=".4f")])
    st.altair_chart(chart,use_container_width=True)
    st.download_button("Download selected fold results",folds.to_csv(index=False),"strokeai_v4_folds.csv","text/csv")
    st.subheader("V3 versus V4 on the same 8,680 records")
    comparison_rows=[{"Metric":label,"V3":b["v3_same_test"][key],"V4":b["test"][key]} for key,label in [("roc_auc","ROC-AUC"),("ap","Average precision"),("precision","Precision"),("recall","Recall"),("f1","F1"),("brier","Brier score")]]
    st.dataframe(pd.DataFrame(comparison_rows).round(5),hide_index=True,use_container_width=True)
    st.subheader("Review-threshold trade-offs")
    points=[]
    for target,t,dev_p,dev_r,test_p,test_r,cm in b["operating_points"]:
        points.append({"Development recall target":target,"Threshold":t,"Development precision":dev_p,"Development recall":dev_r,"Test precision":test_p,"Test recall":test_r,"False positives":cm[0][1],"True positives":cm[1][1]})
    st.dataframe(pd.DataFrame(points).round(5),hide_index=True,use_container_width=True)
    st.caption("All five thresholds were defined on development out-of-fold scores, not optimized on the test set. The default target is 75% development recall. The other operating points are illustrative, not medical recommendations.")
    st.warning("Precision remains low. No independent external validation or prospective clinical study.")
    st.download_button("Download threshold audit",pd.DataFrame(points).to_csv(index=False),"strokeai_v4_thresholds.csv","text/csv")
elif page=="Dataset & methodology":
    st.subheader("Dataset and research methodology")
    st.write("43,400 unique records; 1,462 missing BMI values and 13,292 missing smoking status values. The 22,420-record duplicate dataset was excluded.")
    st.write(f"{d['rows']:,} records, {d['positive']} positive stroke labels, {d['missing_bmi']} missing BMI values; ten predictors, ID excluded.")
    st.dataframe(pd.DataFrame({"Partition":["Development","Held-out test"],"Records":[d["development"],d["test"]]}),hide_index=True,use_container_width=True)
    st.write("80/20 split (seed 42): all 5,110 original records are in development; test records are stratified from the additional same-source records. Five-fold CV in development compared six algorithms, each with and without balanced class weighting. Median imputation, scaling and one-hot encoding fitted within each training fold. Selected model refitted on all development records. Sigmoid recalibration and research threshold estimated from out-of-fold development scores; test labels were not used for these steps.")
    st.write("The selected threshold maximizes precision among development thresholds achieving at least 75% recall. This is an illustrative research rule, not a clinical decision threshold.")
    st.write("Exact single-reference Shapley explanations use all 1,024 feature coalitions and portable LightGBM trees. Missing BMI is imputed by training-fold median; missing smoking status is mapped to Unknown. The 22,420-record duplicate dataset is excluded.")
    st.warning(b["limitations"]+" No verified time horizon, external validation, prospective study or subgroup fairness assessment. The additional-record pool was examined in aggregate with V3. The V4 test partition was not used for V4 fitting.")
    st.markdown("[Source repository](https://github.com/IsseHayatu/stroke-predictor)")
else:
    education()
    st.divider()
    st.subheader("Download research evaluation")
    st.download_button("Download evaluation report (JSON)",json.dumps(evaluation_report(),indent=2),"strokeai_v4_evaluation.json","application/json")
    st.download_button("Download algorithm comparison (CSV)",pd.DataFrame(b["cv"]).to_csv(index=False),"strokeai_v4_comparison.csv","text/csv")
    st.caption("Only aggregate metrics and fictional-result downloads are provided. Raw patient records are not displayed or required at runtime.")

st.divider()
st.caption("StrokeAI Analytics v3 • Educational prototype • No clinical validation")

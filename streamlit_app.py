"""Python/Streamlit interface for the existing research-only stroke model."""
import logging
import math
import numpy as np
import pandas as pd
import streamlit as st
from app import CATEGORIES, NUMERIC, COLUMNS, EXAMPLE, predict_example

st.set_page_config(page_title="Stroke Prediction", page_icon="🧠", layout="centered")
st.title("Stroke Prediction")
st.caption("Retrained binary CNN | Build: cnn-v2-feedback")
st.warning("Fictional examples only. This model is not a validated clinical stroke-risk calculator. Do not enter personal medical information or use the results for diagnosis, treatment or medical decisions.")
st.divider()

DISPLAY_ORDER = ["gender", "hypertension", "heart_disease", "ever_married",
                 "work_type", "Residence_type", "smoking_status", "age",
                 "avg_glucose_level", "bmi"]
PLACEHOLDERS = {"age": "55", "avg_glucose_level": "105", "bmi": "26.5"}

def set_example():
    for key in COLUMNS:
        st.session_state["demo_" + key] = int(EXAMPLE[key]) if key in CATEGORIES else float(EXAMPLE[key])
    st.session_state["demo_confirm"] = False
    st.session_state.pop("demo_result", None)
    st.session_state.pop("demo_submitted_inputs", None)
    st.session_state.pop("demo_error", None)

def reset_form():
    for key in COLUMNS:
        st.session_state["demo_" + key] = None
    st.session_state["demo_confirm"] = False
    st.session_state.pop("demo_result", None)
    st.session_state.pop("demo_submitted_inputs", None)
    st.session_state.pop("demo_error", None)

left, right = st.columns(2)
left.button("Load fictional example", on_click=set_example, use_container_width=True)
right.button("Reset form", on_click=reset_form, use_container_width=True)

with st.form("stroke_demo_form", enter_to_submit=False):
    data = {}
    for i in range(0, len(DISPLAY_ORDER), 2):
        cols = st.columns(2)
        for col, key in zip(cols, DISPLAY_ORDER[i:i+2]):
            with col:
                widget_key = "demo_" + key
                if key in CATEGORIES:
                    label, options = CATEGORIES[key]
                    labels = dict(options)
                    if key == "ever_married":
                        label = "Marital status (ever married)"
                    data[key] = st.selectbox(label, list(labels), index=None,
                                             format_func=lambda code, mapping=labels: mapping[code],
                                             placeholder="Select", key=widget_key)
                else:
                    label, minimum, maximum, step = NUMERIC[key]
                    data[key] = st.number_input(label, min_value=float(minimum),
                                                max_value=float(maximum), value=None,
                                                step=float(step), format="%.2f" if key != "bmi" else "%.1f",
                                                placeholder=PLACEHOLDERS[key], key=widget_key)
    confirmed = st.checkbox("I confirm these are fictional demonstration inputs.", key="demo_confirm")
    submitted = st.form_submit_button("Run model demonstration", type="primary", use_container_width=True)

if submitted:
    st.session_state.pop("demo_result", None)
    st.session_state.pop("demo_submitted_inputs", None)
    st.session_state.pop("demo_error", None)
    if not confirmed:
        st.session_state["demo_error"] = "Confirm that the inputs are fictional."
    elif any(data[key] is None for key in COLUMNS):
        st.session_state["demo_error"] = "Complete all ten fields before running the model."
    else:
        stage = "input validation"
        try:
            for key, (_, options) in CATEGORIES.items():
                if data[key] not in dict(options):
                    raise ValueError("Invalid category")
            for key, (_, minimum, maximum, _) in NUMERIC.items():
                if not math.isfinite(float(data[key])) or not minimum <= data[key] <= maximum:
                    raise ValueError("Invalid numeric value")
            stage = "CNN v2 inference"
            st.session_state["demo_result"] = predict_example(data)
            st.session_state["demo_submitted_inputs"] = dict(data)
        except Exception as exc:
            logging.getLogger(__name__).exception("Research model inference failed at stage: %s", stage)
            st.session_state["demo_error"] = f"Model failed at: {stage} ({type(exc).__name__}). Check Render logs for the complete traceback."

if "demo_error" in st.session_state:
    st.error(st.session_state["demo_error"])
if "demo_result" in st.session_state:
    st.divider()
    st.subheader("Model output")
    output = st.session_state["demo_result"]
    if not isinstance(output, dict) or output.get("version") != "cnn-v2":
        st.info("Run the fictional example again to view the updated output.")
    else:
        scores = output["values"]
        if len(scores) == 1:
            score = float(scores[0])
            st.metric("Model score", f"{score:.3f}")
            st.progress(min(1.0, max(0.0, score)))
            threshold = 0.50
            st.caption("Illustrative demonstration threshold: 0.50. This is a model score, not a medical risk percentage.")
            if score < threshold:
                st.success("Good news for this fictional example! The model score is below the demonstration threshold. This does not prove that a person is healthy or free from stroke risk.")
            else:
                st.warning("This fictional example is above the demonstration threshold. It illustrates a positive model classification, not a stroke diagnosis.")
            st.subheader("General health suggestions")
            submitted_inputs = st.session_state.get("demo_submitted_inputs", {})
            if submitted_inputs.get("hypertension") == 1:
                st.markdown("- High blood pressure: discuss monitoring and management with a healthcare professional.")
            if submitted_inputs.get("heart_disease") == 1:
                st.markdown("- Heart disease: follow professional advice and attend recommended medical reviews.")
            if submitted_inputs.get("smoking_status") == 2:
                st.markdown("- Smoking: seek support to stop smoking.")
            st.markdown("- Eat a balanced diet with fruits, vegetables and less salt.\n- Be physically active as appropriate for your health.\n- Discuss blood pressure, blood sugar and cholesterol checks with a healthcare professional.")
            st.caption("These are general prevention suggestions, not personalized treatment instructions. They apply regardless of the model score.")
            st.markdown("[CDC: Stroke prevention](https://www.cdc.gov/stroke/prevention/)")
            st.info("Sudden facial drooping, arm weakness or speech difficulty requires immediate emergency medical help, regardless of any model score.")
        else:
            st.dataframe(pd.DataFrame({"Output index": range(len(scores)), "Raw score": scores}), hide_index=True)
        st.caption(f"Output shape: {tuple(output['shape'])} | Final activation: {output['activation']}")
        st.info("Raw neural-network output for the last submitted fictional example. The score corresponds to target code 1 in the training data. Class weighting means it is not a calibrated probability; the decision threshold and clinical validity are not established. Do not interpret this as an individual stroke probability or clinical risk category.")

with st.expander("About this research demonstration"):
    st.write("The new compact CNN was trained on 5,110 uploaded dataset records with a 60/20/20 split. Training-only median imputation and scaling were used. Held-out ROC-AUC 0.7991, average precision 0.1976, recall 72%, precision 12.81% at illustrative threshold 0.50. Logistic regression performed slightly better. The archived original invalid model is no longer used. No uploaded model files are accepted, and the application does not intentionally persist submitted inputs beyond the session.")
    st.write("If someone experiences sudden facial drooping, arm weakness, speech difficulty or other possible stroke symptoms, seek emergency medical help immediately.")

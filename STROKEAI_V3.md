# StrokeAI Analytics v3

**Research demonstration only.** The application models retrospective binary stroke labels. It is not a clinical risk calculator or a forecast of future stroke. Use fictional examples only.

## Launch
```sh
pip install -r requirements.txt
streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=10000
```
On Render keep the existing Streamlit command using $PORT. The v3 dashboard uses a compact JSON export and NumPy inference, without TensorFlow, XGBoost, LightGBM or SHAP at runtime.

## Method
5,110 rows; 249 positive labels; 201 missing BMI values. ID excluded. Stratified 80/20 development/test split (seed 42). Five-fold stratified CV on development data; compare six model families with and without balanced weighting. Fit median imputation, scaling and one-hot encoding inside each fold. Fixed modest hyperparameters; no exhaustive search. Choose highest mean AP, preferring logistic regression within 0.02 AP for transparent, lightweight inference. Sigmoid recalibration and threshold selection use out-of-fold development predictions. Threshold targets at least 75% development recall, maximizing precision among eligible thresholds. Final model fitted on all development records.

## Results
LightGBM had highest CV AP (0.2062), logistic regression selected (0.1932). On 1,022 test rows: ROC-AUC 0.8429, AP 0.2677, recall 0.80, precision 0.15625, F1 0.2614, Brier 0.04072. Confusion matrix [[756,216],[10,40]]. Test set used in prior project versions; not independent external validation. Conditional bootstrap intervals and all comparison results are in stroke_v3.json. Low precision and unknown clinical generalizability preclude clinical use.

## Files
- streamlit_app.py — v3 dashboard
- stroke_v3.py — calibrated model inference and exact grouped linear additive log-odds explanations
- stroke_v3.json — learned coefficients, preprocessing, calibration, aggregate metrics and chart points
- streamlit_cnn_v2.py — archived working v2 Streamlit interface
- app.py — older Flask fallback; not the v3 dashboard

The model explanation is the interventional linear SHAP decomposition on log-odds relative to the development mean, grouped by original feature. It is not causal. No heavy explanation library is needed. Report downloads contain aggregate evaluation or fictional scores, not raw dataset rows. No new raw dataset was uploaded for v3. Existing older artifacts were not removed.

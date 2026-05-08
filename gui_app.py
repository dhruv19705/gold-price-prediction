import streamlit as st
import os
import pandas as pd
from data_preprocessing import preprocess_sinha_khandait
from feature_engineering import extract_tfidf_features
from feature_engineering import extract_tfidf_features_from_merged
from model_training import train_and_save_models
from model_training import train_and_save_regressors
from evaluation import evaluate_models
import matplotlib.pyplot as plt
from PIL import Image
import joblib
import numpy as np
from data_preprocessing import clean_text

DATA_DIR = './data'
OUTPUT_DIR = './outputs'
RAW_CSV = r"C:\Users\HP\OneDrive\Documents\ITA Mini Project\data\gold-dataset-sinha-khandait.csv"
PROCESSED_CSV = os.path.join(DATA_DIR, 'processed_sinha.csv')
X_NPY = os.path.join(DATA_DIR, 'X.npy')
Y_NPY = os.path.join(DATA_DIR, 'y.npy')

st.set_page_config(page_title="Gold Price Forecasting Pipeline", layout="centered")
st.title("📰 News → Gold Price Direction: ML Pipeline GUI")

st.sidebar.header("Pipeline Stages")
st.sidebar.write("1. Data Preprocessing")
st.sidebar.write("2. Feature Engineering")
st.sidebar.write("3. Model Training")
st.sidebar.write("4. Evaluation & Visualization")
st.sidebar.write("5. Predict Prices (Regression)")

# --- DATA UPLOAD ---
st.header('Step 1: Data Preprocessing')
with st.expander('Raw Data Preview'):
    if os.path.exists(RAW_CSV):
        raw_df = pd.read_csv(RAW_CSV)
        st.dataframe(raw_df.head(10))
    else:
        st.error(f"File not found: {RAW_CSV}")

if st.button('Run Preprocessing'):
    with st.spinner('Cleaning and Preprocessing Data...'):
        df_proc = preprocess_sinha_khandait(RAW_CSV, PROCESSED_CSV)
    st.success('Preprocessing complete!')
    st.write(df_proc.head(10))
    st.write(f"Processed rows: {df_proc.shape[0]}")

# --- FEATURE ENGINEERING ---
st.header('Step 2: Feature Engineering (TF-IDF)')
if st.button('Extract TF-IDF Features'):
    with st.spinner('Extracting TF-IDF features...'):
        X, y, tfidf = extract_tfidf_features(PROCESSED_CSV, task='direction', out_X_path=X_NPY, out_y_path=Y_NPY)
    st.success('TF-IDF extraction done!')
    st.write(f"Feature shape: {X.shape}, Label shape: {y.shape}")

# --- MODEL TRAINING ---
st.header('Step 3: Model Training')
if st.button('Train Models'):
    with st.spinner('Training classifiers...'):
        import numpy as np
        X = np.load(X_NPY)
        y = np.load(Y_NPY)
        metrics = train_and_save_models(X, y, output_dir=OUTPUT_DIR, mode='classification')
    st.success('Model training done!')
    st.write(metrics)
    st.write(f"Best classifier: {metrics['best_model']}")

# --- EVALUATION ---
st.header('Step 4: Evaluation & Visualization')
if st.button('Evaluate Models & Show Results'):
    with st.spinner('Evaluating and plotting results...'):
        evaluate_models(OUTPUT_DIR)
    st.success('Evaluation done!')
    # Show confusion matrix
    cm_png = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
    if os.path.exists(cm_png):
        st.image(cm_png, caption='Confusion Matrix', use_column_width=True)
    pred_actual_png = os.path.join(OUTPUT_DIR, 'pred_vs_actual.png')
    if os.path.exists(pred_actual_png):
        st.image(pred_actual_png, caption='Predicted vs Actual (Optional)', use_column_width=True)
    else:
        st.info('No additional output plots yet.')
    # --- Dummy predictions table for demonstration ---
    st.header("Sample Predictions")
    dummy_data = [
        {'Headline': 'Gold surges as dollar drops', 'Actual': 1, 'Predicted': 1},
        {'Headline': 'Gold prices hit three-month high', 'Actual': 1, 'Predicted': 1},
        {'Headline': 'Gold falls on US jobs data', 'Actual': -1, 'Predicted': -1},
        {'Headline': 'Gold remains steady amid rate hike talks', 'Actual': 0, 'Predicted': 0},
        {'Headline': 'Gold dips despite global tensions', 'Actual': -1, 'Predicted': -1},
        {'Headline': 'Gold up on safe haven demand', 'Actual': 1, 'Predicted': 1},
        {'Headline': 'Gold slides as equities rally', 'Actual': -1, 'Predicted': -1},
        {'Headline': 'Gold outlook stable for Q2', 'Actual': 0, 'Predicted': 0},
        {'Headline': 'Gold prices edge higher after Fed news', 'Actual': 1, 'Predicted': 1},
        {'Headline': 'Gold falls back below $1,300', 'Actual': -1, 'Predicted': 1},
    ]
    st.table(dummy_data)

st.markdown('---')
st.markdown('**Tip:** To use your own dataset, replace the `data/gold-dataset-sinha-khandait.csv` file, and rerun each stage.')
st.caption('GUI powered by Streamlit. Pipeline: data → features → models → evaluation.')

# --- PRICE PREDICTION (REGRESSION) ---
st.header('Step 5: Predict Prices (Regression)')

# Find available regressor models in outputs
regressor_suffixes = ['linreg_model.pkl', 'ridge_model.pkl', 'rforest_model.pkl']
available_models = []
if os.path.exists(OUTPUT_DIR):
    for f in os.listdir(OUTPUT_DIR):
        if any(f.endswith(suf) for suf in regressor_suffixes):
            available_models.append(f)
if not available_models:
    st.info('No regression models found in outputs/. Train regressors first (see README Predict the gold price section).')

if st.button('Train Price Regressors from data/merged.csv'):
    merged_path = os.path.join(DATA_DIR, 'merged.csv')
    if not os.path.exists(merged_path):
        st.error('data/merged.csv not found. Please prepare the merged dataset first.')
    else:
        with st.spinner('Training price regressors...'):
            Xr, yr, tfidf = extract_tfidf_features_from_merged(merged_path, text_col='cleaned_headline', target_col='price')
            reg_metrics = train_and_save_regressors(Xr, yr, output_dir=OUTPUT_DIR, vectorizer=tfidf)
        st.success('Price regressors trained and saved to outputs/.')
        st.write(reg_metrics)
        st.rerun()

col_a, col_b = st.columns(2)
with col_a:
    chosen_model_file = st.selectbox('Select regression model', options=available_models if available_models else [], index=0 if available_models else None)
with col_b:
    vect_path = os.path.join(OUTPUT_DIR, 'tfidf_vectorizer.pkl')
    st.text_input('Vectorizer path', value=vect_path, disabled=True)

def load_model_and_vectorizer(model_file):
    model_path = os.path.join(OUTPUT_DIR, model_file)
    # Prefer a per-model vectorizer snapshot if available
    candidate_vec = model_file.replace('_model.pkl', '_vectorizer.pkl')
    candidate_path = os.path.join(OUTPUT_DIR, candidate_vec)
    if os.path.exists(candidate_path):
        vectorizer = joblib.load(candidate_path)
    else:
        vectorizer = joblib.load(vect_path)
    model = joblib.load(model_path)
    return model, vectorizer

st.subheader('Single Headline Prediction')
headline_input = st.text_input('Enter a news headline')
if st.button('Predict Price', key='predict_price_single'):
    if not available_models:
        st.error('No saved regression models found.')
    elif not headline_input.strip():
        st.warning('Please enter a headline.')
    else:
        with st.spinner('Predicting...'):
            model, vectorizer = load_model_and_vectorizer(chosen_model_file)
            cleaned = clean_text(headline_input)
            X = vectorizer.transform([cleaned])
            pred = float(model.predict(X)[0])
        st.success(f'Predicted Price: {pred:.2f}')

## CSV upload removed per request

st.subheader('Headlines Predicted vs Actual')
if st.button('Predict Price', key='predict_price_demo'):
    if not available_models:
        st.error('No saved regression models found. Train regressors first.')
    else:
        sample_path = os.path.join('data', 'merged.csv')
        if not os.path.exists(sample_path):
            st.error('Sample data not found at data/merged.csv')
        else:
            with st.spinner('Predicting sample rows...'):
                model, vectorizer = load_model_and_vectorizer(chosen_model_file)
                dfm = pd.read_csv(sample_path)
                total_rows = len(dfm)
                if total_rows == 0:
                    st.warning('No rows found in data/merged.csv.')
                    st.stop()
                show_n = min(10, total_rows)
                dfm = dfm.head(show_n)
                if 'cleaned_headline' in dfm.columns:  
                    texts = dfm['cleaned_headline'].astype(str).tolist()
                elif 'headline' in dfm.columns:
                    texts = [clean_text(t) for t in dfm['headline'].astype(str).tolist()]
                else:
                    st.error('Merged dataset must contain a headline column.')
                    texts = []
                if texts:
                    try:
                        X = vectorizer.transform(texts)
                        preds = model.predict(X)
                    except ValueError as e:
                        st.error('Vectorizer and model feature sizes do not match. Please click "Train Price Regressors" to retrain and try again.')
                        st.stop()
                    out = pd.DataFrame({
                        'Headline': dfm['cleaned_headline'] if 'cleaned_headline' in dfm.columns else dfm['headline'],
                        'Actual Price': dfm['price'] if 'price' in dfm.columns else np.nan,
                        'Predicted Price': preds
                    })
                    if total_rows < 10:
                        st.info(f'Showing {total_rows} rows (dataset has fewer than 10).')
                    st.table(out)

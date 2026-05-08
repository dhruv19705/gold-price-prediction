# News Headlines → Gold Price Forecasting

This project explores the correlation between financial news sentiment and gold price movements, using NLP and machine learning.

## Pipeline
1. **Data Preprocessing** — Clean & merge daily news/headline text with gold prices.
2. **Feature Engineering** — Convert text to vectors (TF-IDF, Word2Vec, or BERT).
3. **Model Training** — Train a regressor/classifier to predict next-day gold price/trend.
4. **Evaluation** — Metrics (MSE, MAE); visualize predicted vs actual price.

## File Structure
- `data_preprocessing.py`
- `feature_engineering.py`
- `model_training.py`
- `evaluation.py`
- `main.py`
- `data/` (with `gold_prices.csv`, `news_headlines.csv`)

## Usage
1. Place/collect raw data in `data/`.
2. Run pipeline:
    ```bash
    python main.py
    ```
3. View outputs in `/outputs` (created automatically) and evaluation plots.

 ### Predict the gold price (regression)
 You can train and use regressors with a merged dataset (e.g., `data/merged.csv` with columns `date, cleaned_headline, price`).

 - Extract TF-IDF and train regressors in code (example):
   ```python
   from feature_engineering import extract_tfidf_features_from_merged
   from model_training import train_and_save_regressors

   X, y, _ = extract_tfidf_features_from_merged('data/merged.csv', text_col='cleaned_headline', target_col='price')
   metrics = train_and_save_regressors(X, y, output_dir='./outputs')
   print(metrics)
   ```

 - Predict prices for new headline(s) using the saved model and vectorizer:
   ```bash
   # Single headline
   python predict_price.py --headline "Gold rises as dollar weakens"

   # Or from a CSV with a 'headline' column
   python predict_price.py --input_csv data/my_headlines.csv --text_col headline
   ```
   By default this uses `outputs/tfidf_vectorizer.pkl` and `outputs/ridge_model.pkl`. Choose another model via `--model`.

## Run the Streamlit GUI
1. Install dependencies (once):
    ```bash
    pip install -r requirements.txt
    ```
2. Start the app:
    ```bash
    streamlit run gui_app.py
    ```
3. Your browser will open automatically. If not, visit the printed local URL.

## Dependencies
See `requirements.txt`.

## Sample Visualization
![Predicted vs Actual](outputs/sample_plot.png)

"""
main.py
Runs pipeline for Sinha-Khandait gold news dataset, price direction classification.
"""
import os
from data_preprocessing import preprocess_sinha_khandait
from feature_engineering import extract_tfidf_features
from model_training import train_and_save_models
from evaluation import evaluate_models

DATA_DIR = './data'
OUTPUT_DIR = './outputs'
RAW_CSV = os.path.join(DATA_DIR, 'gold-dataset-sinha-khandait.csv')
PROCESSED_CSV = os.path.join(DATA_DIR, 'processed_sinha.csv')
X_NPY = os.path.join(DATA_DIR, 'X.npy')
Y_NPY = os.path.join(DATA_DIR, 'y.npy')

def run_pipeline():
    print('Preprocessing Sinha-Khandait gold news...')
    processed = preprocess_sinha_khandait(RAW_CSV, PROCESSED_CSV)
    print(f'Processed {len(processed)} news rows.')
    print('Extracting TF-IDF features and multiclass target...')
    X, y, _ = extract_tfidf_features(PROCESSED_CSV, task='direction', out_X_path=X_NPY, out_y_path=Y_NPY)
    print(f'Feature shape: {X.shape}, Label shape: {y.shape}')
    print('Training classifiers...')
    metrics = train_and_save_models(X, y, output_dir=OUTPUT_DIR, mode='classification')
    print(f'Best classifier: {metrics["best_model"]}')
    print('Evaluating models and creating visual output...')
    evaluate_models(OUTPUT_DIR)

def main():
    run_pipeline()

if __name__ == '__main__':
    main()

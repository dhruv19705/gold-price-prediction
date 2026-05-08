"""
predict_price.py
Predict gold price from one or more headlines using saved TF-IDF and a trained regressor.

Usage examples:
  python predict_price.py --headline "Gold rises as dollar weakens"
  python predict_price.py --input_csv data/my_headlines.csv --text_col headline
  python predict_price.py --model outputs/ridge_model.pkl
  # Show predicted vs actual using saved test split
  python predict_price.py --compare_test --model outputs/ridge_model.pkl
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from typing import List
from data_preprocessing import clean_text


def load_texts_from_args(headline: str, input_csv: str, text_col: str) -> List[str]:
    if headline:
        return [headline]
    if input_csv:
        df = pd.read_csv(input_csv)
        if text_col not in df.columns:
            raise ValueError(f"Column '{text_col}' not found in {input_csv}")
        return df[text_col].astype(str).tolist()
    raise ValueError("Provide either --headline or --input_csv")


def main():
    parser = argparse.ArgumentParser(description='Predict gold price from news headline(s).')
    parser.add_argument('--headline', type=str, default=None, help='Single headline text to predict price for')
    parser.add_argument('--input_csv', type=str, default=None, help='CSV containing headlines')
    parser.add_argument('--text_col', type=str, default='headline', help='Text column name in CSV (default: headline)')
    parser.add_argument('--target_col', type=str, default='price', help='Optional actual price column in CSV for comparison')
    parser.add_argument('--vectorizer', type=str, default='./outputs/tfidf_vectorizer.pkl', help='Path to saved TF-IDF vectorizer')
    parser.add_argument('--model', type=str, default='./outputs/ridge_model.pkl', help='Path to saved regressor model')
    parser.add_argument('--compare_test', action='store_true', help='If set, compare predictions vs actual using saved test split in outputs/')
    parser.add_argument('--show_n', type=int, default=10, help='Number of rows to display when showing predicted vs actual')
    args = parser.parse_args()

    # Case 1: If requested, compare on saved test split
    if args.compare_test:
        import os
        tfidf = joblib.load(args.vectorizer)
        model = joblib.load(args.model)
        xt = os.path.join('./outputs','X_test.npy')
        yt = os.path.join('./outputs','y_test.npy')
        if not (os.path.exists(xt) and os.path.exists(yt)):
            print("Saved test split not found in ./outputs. Train models first.")
            return
        X_test = np.load(xt, allow_pickle=True)
        y_test = np.load(yt, allow_pickle=True)
        y_pred = model.predict(X_test)
        print("Index\tActual\tPredicted")
        for i, (a, p) in enumerate(zip(y_test[:args.show_n], y_pred[:args.show_n])):
            print(f"{i}\t{float(a):.2f}\t{float(p):.2f}")
        mae = float(np.mean(np.abs(y_test - y_pred)))
        rmse = float(np.sqrt(np.mean((y_test - y_pred)**2)))
        print(f"MAE: {mae:.3f}\tRMSE: {rmse:.3f}")
        return

    texts = load_texts_from_args(args.headline, args.input_csv, args.text_col)
    cleaned = [clean_text(t) for t in texts]
    tfidf = joblib.load(args.vectorizer)
    X = tfidf.transform(cleaned)
    model = joblib.load(args.model)
    preds = model.predict(X)

    # Case 2: If input_csv has actual prices, show predicted vs actual
    if args.input_csv is not None:
        df = pd.read_csv(args.input_csv)
        has_actual = args.target_col in df.columns
        if has_actual:
            actual = df[args.target_col].values[:len(preds)]
            print("Index\tActual\tPredicted\tHeadline")
            for i, (a, p, t) in enumerate(zip(actual[:args.show_n], preds[:args.show_n], texts[:args.show_n])):
                print(f"{i}\t{a:.2f}\t{float(p):.2f}\t{t}")
            # Summary metrics
            mae = float(np.mean(np.abs(actual - preds[:len(actual)])))
            rmse = float(np.sqrt(np.mean((actual - preds[:len(actual)])**2)))
            print(f"MAE: {mae:.3f}\tRMSE: {rmse:.3f}")
        else:
            for t, p in zip(texts, preds):
                print(f"{float(p):.2f}\t| {t}")
        return

    # Case 3: Single headline(s) without actuals
    for t, p in zip(texts, preds):
        print(f"{float(p):.2f}\t| {t}")


if __name__ == '__main__':
    main()



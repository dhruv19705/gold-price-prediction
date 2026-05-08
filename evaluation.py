"""
evaluation.py
Evaluates classification of price direction using trained classifiers; prints actual vs predicted, accuracy, best model, and detailed classification report and confusion matrix.
"""
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
import pandas as pd
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_models(model_dir='./outputs'):
    X_test = np.load(f'{model_dir}/X_test.npy')
    y_test = np.load(f'{model_dir}/y_test.npy')
    # Only use classifier models by name
    classifier_suffixes = ['logreg_model.pkl', 'rf_cls_model.pkl', 'ridge_cls_model.pkl']
    model_paths = [f for f in os.listdir(model_dir) if any(f.endswith(suf) for suf in classifier_suffixes)]
    skipped = [f for f in os.listdir(model_dir) if (f.endswith('_model.pkl') and f not in model_paths)]
    if skipped:
        print("WARNING: Detected and skipping non-classifier models:", skipped)
    preds_dict = {}
    acc_dict = {}
    table = []
    for mfile in model_paths:
        name = mfile.replace('_model.pkl', '')
        model = joblib.load(os.path.join(model_dir, mfile))
        y_pred = model.predict(X_test)
        if name == 'xgb_cls':
            # xgboost outputs 0,1,2: map back to -1,0,1
            y_pred = np.where(y_pred == 0, -1, np.where(y_pred == 1, 0, 1))
        preds_dict[name] = y_pred
        acc = accuracy_score(y_test, y_pred)
        acc_dict[name] = acc
        for i in range(min(10, len(y_test))):
            if i >= len(table):
                table.append([i, y_test[i]])
            table[i].append(y_pred[i])
    headers = ['Index', 'Actual'] + list(preds_dict.keys())
    print("\n--- Predictions vs Actuals (first 10 samples) ---")
    print(tabulate(table, headers=headers, tablefmt="github"))
    print("\nClassifier Accuracies:")
    for m, acc in acc_dict.items():
        print(f"{m}: {acc:.3f}")
    best_model = max(acc_dict, key=acc_dict.get)
    print(f"\nBest model: {best_model} (Accuracy={acc_dict[best_model]:.3f})")
    print("\n--- Classification Report (Best Model) ---")
    print(classification_report(y_test, preds_dict[best_model]))
    cm = confusion_matrix(y_test, preds_dict[best_model], labels=[-1,0,1])
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Down','Const','Up'], yticklabels=['Down','Const','Up'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir,'confusion_matrix.png'))
    plt.close()
    print(f"Confusion matrix plot saved to {os.path.join(model_dir,'confusion_matrix.png')}")

def main():
    evaluate_models()

if __name__ == '__main__':
    main()

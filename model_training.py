"""
model_training.py
Trains classifiers to predict gold price direction (up/constant/down) from headlines. Now includes XGBoost classifier.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

def train_and_save_models(X, y, output_dir='./outputs', mode='classification'):
    os.makedirs(output_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    classifiers = {
        'ridge_cls': RidgeClassifier(),
        'logreg': LogisticRegression(max_iter=1000),
        'rf_cls': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    if HAS_XGB:
        # remap y for XGB: -1,0,1 → 0,1,2
        y_xgb = np.where(y == -1, 0, np.where(y == 0, 1, 2))
        y_train_xgb = np.where(y_train == -1, 0, np.where(y_train == 0, 1, 2))
        y_test_xgb = np.where(y_test == -1, 0, np.where(y_test == 0, 1, 2))
        classifiers['xgb_cls'] = XGBClassifier(eval_metric='mlogloss', use_label_encoder=False)
    metrics = {}
    best_acc = -1
    best_model = None
    for name, model in classifiers.items():
        if name == 'xgb_cls':
            model.fit(X_train, y_train_xgb)
            preds_xgb = model.predict(X_test)
            # map 0,1,2 → -1,0,1 for eval
            preds = np.where(preds_xgb == 0, -1, np.where(preds_xgb == 1, 0, 1))
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        metrics[name] = {
            'accuracy': acc,
            'report': classification_report(y_test, preds, output_dict=True)
        }
        joblib.dump(model, f'{output_dir}/{name}_model.pkl')
        if acc > best_acc:
            best_acc = acc
            best_model = name
    np.save(f'{output_dir}/X_test.npy', X_test)
    np.save(f'{output_dir}/y_test.npy', y_test)
    metrics['best_model'] = best_model
    return metrics

def train_and_save_regressors(X, y, output_dir='./outputs', vectorizer=None):
    """
    Train and persist multiple regressors for gold price prediction.
    Saves: linreg_model.pkl, ridge_model.pkl, rforest_model.pkl, along with X_test.npy and y_test.npy
    Returns a dict of metrics including best model by lowest MAE.
    """
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    os.makedirs(output_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    regressors = {
        'linreg': LinearRegression(),
        'ridge': Ridge(random_state=42),
        'rforest': RandomForestRegressor(n_estimators=200, random_state=42)
    }
    metrics = {}
    best_model = None
    best_mae = float('inf')
    for name, model in regressors.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        # Compute RMSE for broader sklearn compatibility
        rmse = (mean_squared_error(y_test, preds)) ** 0.5
        r2 = r2_score(y_test, preds)
        metrics[name] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2
        }
        joblib.dump(model, f'{output_dir}/{name}_model.pkl')
        # Optionally save a per-model vectorizer snapshot to ensure feature compatibility
        if vectorizer is not None:
            try:
                joblib.dump(vectorizer, f'{output_dir}/{name}_vectorizer.pkl')
            except Exception:
                pass
        if mae < best_mae:
            best_mae = mae
            best_model = name
    np.save(f'{output_dir}/X_test.npy', X_test)
    np.save(f'{output_dir}/y_test.npy', y_test)
    metrics['best_model'] = best_model
    return metrics

def main():
    X = np.load('./data/X.npy')
    y = np.load('./data/y.npy')
    metrics = train_and_save_models(X, y, mode='classification')
    print('All classification metrics:', metrics)
    print(f"Best classifier: {metrics['best_model']}")
    if not HAS_XGB:
        print('(Tip: Install xgboost for even better results! Run: pip install xgboost)')

if __name__ == '__main__':
    main()

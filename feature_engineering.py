"""
feature_engineering.py
Extracts text features from Sinha-Khandait's news headline dataset for classification or regression.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def extract_tfidf_features(input_csv, task='direction', out_X_path=None, out_y_path=None):
    '''
    task: 'direction' => up/down/constant multiclass classification
          'sentiment' => use sentiment_label
    '''
    df = pd.read_csv(input_csv)
    tfidf = TfidfVectorizer(max_features=300)
    X = tfidf.fit_transform(df['cleaned_headline'].astype(str)).toarray()
    # multiclass: direction: 1=up, 0=constant, -1=down
    if task == 'direction':
        def get_label(row):
            if row['Price Direction Up'] == 1:
                return 1
            elif row['Price Direction Down'] == 1:
                return -1
            else:
                return 0
        y = df.apply(get_label, axis=1).values
    elif task == 'sentiment':
        y = df['sentiment_label'].values
    else:
        raise ValueError('Unknown task')
    if out_X_path:
        np.save(out_X_path, X)
    if out_y_path:
        np.save(out_y_path, y)
    # Save fitted TF-IDF vectorizer for later use (dashboards etc)
    import joblib
    joblib.dump(tfidf, './outputs/tfidf_vectorizer.pkl')
    return X, y, tfidf

# OPTIONAL: BERT Embeddings (placeholder example)
def extract_bert_features(input_csv, text_col='cleaned_headline'):
    """Stub: Plug in transformer model for advanced usage."""
    pass

def extract_tfidf_features_from_merged(input_csv, text_col='cleaned_headline', target_col='price', out_X_path=None, out_y_path=None):
    """
    Build TF-IDF features from a merged dataset that already contains text and numeric price.
    Expects columns: text_col (default 'cleaned_headline'), target_col (default 'price').
    Returns X (np.ndarray), y (np.ndarray), fitted TfidfVectorizer.
    """
    df = pd.read_csv(input_csv)
    tfidf = TfidfVectorizer(max_features=300)
    X = tfidf.fit_transform(df[text_col].astype(str)).toarray()
    y = df[target_col].values.astype(float)
    if out_X_path:
        np.save(out_X_path, X)
    if out_y_path:
        np.save(out_y_path, y)
    # Save fitted TF-IDF vectorizer for later use
    import joblib
    joblib.dump(tfidf, './outputs/tfidf_vectorizer.pkl')
    return X, y, tfidf

def main():
    X, y, _ = extract_tfidf_features('./data/processed_sinha.csv')
    print('Feature shape:', X.shape, 'Label shape:', y.shape)
    print('Sample labels:', y[:10])

if __name__ == '__main__':
    main()

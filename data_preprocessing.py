"""
data_preprocessing.py
Cleans and processes the Sinha-Khandait gold news dataset for modelling.
"""
import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(cleaned_tokens)

def preprocess_sinha_khandait(input_csv, output_path=None):
    df = pd.read_csv(input_csv)
    # Robust date parsing with mixed/inconsistent formats
    df['date'] = pd.to_datetime(df['Dates'], errors='coerce', dayfirst=True, infer_datetime_format=True)
    df = df.dropna(subset=['date'])  # Drop rows with unparsed dates
    df['headline'] = df['News']
    df['cleaned_headline'] = df['headline'].astype(str).apply(clean_text)
    # Optionally encode 'Price Sentiment' as numeric for downstream task
    sentiment_map = {'positive':1, 'neutral':0, 'none':0, 'negative':-1}
    df['sentiment_label'] = df['Price Sentiment'].map(sentiment_map)
    select_cols = ['date','headline','cleaned_headline',
                  'Price Direction Up','Price Direction Constant','Price Direction Down',
                  'sentiment_label']
    df_proc = df[select_cols]
    if output_path:
        df_proc.to_csv(output_path, index=False)
    return df_proc

def main():
    processed = preprocess_sinha_khandait('./data/gold-dataset-sinha-khandait.csv', './data/processed_sinha.csv')
    print(processed.head())
    print(f"Processed rows: {processed.shape[0]}")

if __name__ == '__main__':
    main()

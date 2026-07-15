import os
import pickle
import pandas as pd
import sys

# Ensure FlaskFiles is in path for importing preprocessing
sys.path.append(os.path.join(os.path.dirname(__file__), 'FlaskFiles'))
import preprocessing

def model(df):
    """
    Predict sentiment for a given pandas DataFrame.
    Assumes the first column of the DataFrame contains the texts.
    """
    base_dir = os.path.dirname(__file__)
    clf_path = os.path.join(base_dir, 'FlaskFiles', 'nb_clf.pkl')
    tfidf_path = os.path.join(base_dir, 'tfidf_model.pkl')
    
    with open(clf_path, 'rb') as f:
        clf = pickle.load(f)
    with open(tfidf_path, 'rb') as f:
        cv = pickle.load(f)
        
    # Assume the text to classify is in the first column
    text_column = df.columns[0]
    texts = df[text_column].astype(str).tolist()
    
    # Preprocess text
    cleaned_texts = preprocessing.text_Preprocessing(texts)
    
    # Transform and predict
    vect = cv.transform(cleaned_texts)
    predictions = clf.predict(vect)
    
    # Map predictions to labels (0: Negative, 1: Positive, 2: Neutral)
    label_map = {0: "Negative", 1: "Positive", 2: "Neutral"}
    df['Sentiment'] = [label_map.get(pred, "Unknown") for pred in predictions]
    
    return df

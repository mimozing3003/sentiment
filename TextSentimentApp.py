# streamlit run TextSentimentApp.py

import streamlit as st
import streamlit.components.v1 as components
import numpy as np

# for crunching github data
import requests
import json
import time
import datetime
import os
import fnmatch
import pandas as pd

# NLP Packages
from textblob import TextBlob
import random
import time

import keras
from keras.preprocessing import sequence
from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation
from keras.layers import Embedding
from keras.layers import Conv1D, GlobalMaxPooling1D
from keras.datasets import imdb

from keras.layers import LSTM


def find(pattern, path):
    result = []
    for root, dirs, files in os.walk(path):
        for name in files:
            if fnmatch.fnmatch(name, pattern):
                result.append(os.path.join(root, name))
    return result
# a load function with
# @st.cache
# list out the loading weight functionalities for the models :
@st.cache
def load_intermediate():
    files = find("adam_acc_8643",  os.getcwd())
    # model=keras.models.load_model("/content/adam_acc_8643.h5")
    model = keras.models.load_model(files[0])
    return model


def model_TextBlob(text_input):
    blob = TextBlob(str(text_input))
    return (blob.sentiment.polarity+1)/2


def get_fixed_word_to_id_dict():
    INDEX_FROM = 3   # word index offset

    word_to_id = keras.datasets.imdb.get_word_index()
    word_to_id = {k: (v+INDEX_FROM) for k, v in word_to_id.items()}
    word_to_id[" "] = 0
    word_to_id["<START>"] = 1
    word_to_id["<UNK>"] = 2
    return word_to_id


def decode_to_sentence(data_point):
    NUM_WORDS = 1000  # only use top 1000 words

    word_to_id = get_fixed_word_to_id_dict()

    id_to_word = {value: key for key, value in word_to_id.items()}
    return ' '.join(id_to_word[id] for id in data_point)


def encode_sentence(sent):
    # print(sent)
    encoded = []

    word_to_id = get_fixed_word_to_id_dict()

    for w in sent.split(" "):
        if w in word_to_id:
            encoded.append(word_to_id[w])
        else:
            encoded.append(2)        # We used '2' for <UNK>
    return encoded


def model_KerasIntermediate(text_input):
    np_load_old = np.load   # save old function for calling later

    # modify the default parameters of np.load
    np.load = lambda *a, **k: np_load_old(*a, allow_pickle=True)

    print('Build model...')

    l = """
    model = Sequential()
    model.add(Embedding(max_features, 128))
    model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(1, activation='sigmoid'))

    # try using different optimizers and different optimizer configs
    model.compile(loss='binary_crossentropy',
                optimizer='adam',
                metrics=['accuracy'])
    """
    model = load_intermediate()

    test_sentences = []

    test_sentence = str(text_input)
    test_sentence = encode_sentence(test_sentence)
    test_sentences.append(test_sentence)
    test_sentences = sequence.pad_sequences(test_sentences, maxlen=400)
    predictions = model.predict(test_sentences)
    return predictions[0]


def predictor_page():
    # this page will be responsible for dealing with the predictions

    # decorations
    html_temp = """
    <div style="background-color:#000000;padding:10px">
    <h2 style="color:white;text-align:center;"><b>Text Sentiment Analysis Predictor</b></h2>
    </div>
    """
    st.markdown(html_temp, unsafe_allow_html=True)
    st.markdown("""<br>""", unsafe_allow_html=True)

    MODELS = {"Basic": model_TextBlob, "Intermediate": model_KerasIntermediate,
              "Complex": model_KerasIntermediate}
    # allow choice of models
    option = st.selectbox(
        'Choose an NLP Model Complexity:', list(MODELS.keys()))
    # print(MODELS.keys)
    current_model = MODELS[option]

    random_text_string = "Hello World"
    # warming up the model

    results = current_model(random_text_string)
    # run the model load functions here:

    # create text input
    text_label = "Text to Analyze"
    filled_text = "Enter your text here"
    ip = st.text_input(text_label, filled_text)  # , height=600 not merged yet
    show_preds = False
    # print(ip)

    show_preds = False if ((ip == filled_text) or (ip == "")) else True
    # print(show_preds)

    rm = """
    # for instant predictions or lazy predictions
    # perform predictions instantly or wait for user to press a button
    inst = st.checkbox("Instantaneous Predictions", True)
    if inst is False:
        preds=st.button("Predict")
    """

    # show results
    if (show_preds == True):
        positivity_scale = current_model(ip)
        # perform thresholding methods
        p = positivity_scale
        result = ["Hate" if p <= 0.25 else "Demoralizing" if p <=
                  0.50 else "Appreciation" if p <= 0.75 else "Overwhelming"]
        result = str(result[0]) + " Speech"
        st.success('Predicted Text Class : {}'.format(result))

        filling_up_bar = """
        latest_iteration = st.empty()
        bar = st.progress(0)
        for i in range(int(positivity_scale)):
            latest_iteration.text(f'Measured Positivity : {i+1}')
            bar.progress(i + 1)
        """
        latest_iteration = st.empty()
        latest_iteration.text('Measured Positivity : ' +
                              str(positivity_scale*100) + " %")
        bar = st.progress(positivity_scale)

        st.balloons()

    # st.write("Note: High Complexity/Long Text Inputs may be computationally expensive and might lead to delayed processes & performance issues.")
    st.markdown("##### Note: High Complexity/Long Text Inputs may be computationally expensive and might lead to delayed processes & performance issues.")


def about_page():
    html_temp = """
    <div style="background-color:#000000;padding:10px">
    <h2 style="color:white;text-align:center;"><b>About the Project</b></h2>
    </div>
    """
    st.markdown(html_temp, unsafe_allow_html=True)

    topic = """
    <br>
    'Text Sentiment Analysis' in 'Python' using 'Natural Language Processing (NLP)' for Negative/Positive Content Predictions.   
    Developed by <b>Somujit</b> and deployed on the Cloud using 'Streamlit'.
    
    The primary objective of this project is to predict the positivity in a given text and to perform classification over the 
    following speech categories :
    - Overwhelming Speech
    - Appreciation Speech
    - Demoralizing Speech
    - Hate Speech
    ---
    """
    st.markdown(topic, unsafe_allow_html=True)


def sidebar_nav():
    st.sidebar.markdown("""## Navigation Bar: <br> """, unsafe_allow_html=True)
    st.markdown("""<br><br>""", unsafe_allow_html=True)
    current_page = st.sidebar.radio(
        " ", ["Predictions", "About"])

    sidetext = """
    <br><br><br><br><br>Thank you for visiting this application.
    """
    st.sidebar.markdown(sidetext, unsafe_allow_html=True)

    all_pages = {"Predictions": predictor_page, "About": about_page}

    func = all_pages[current_page]
    func()


ROOT_DIRECTORY = os.getcwd()
sidebar_nav()

# -*- coding: utf-8 -*-
import sys
import os
from flask import Flask,render_template,url_for,request
import pickle

# Add FlaskFiles to path for importing preprocessing
sys.path.append(os.path.join(os.path.dirname(__file__), 'FlaskFiles'))
import preprocessing

# load the model from disk
base_dir = os.path.dirname(__file__)
clf_path = os.path.join(base_dir, 'FlaskFiles', 'nb_clf.pkl')
tfidf_path = os.path.join(base_dir, 'tfidf_model.pkl')

clf = pickle.load(open(clf_path, 'rb'))
cv = pickle.load(open(tfidf_path, 'rb'))
app = Flask(__name__)

@app.route('/')
def home():
	return render_template('home.html')

@app.route('/predict',methods=['POST'])
def predict():
    if request.method == 'POST':
        message = request.form['message']
        if(len(message)>2):
            text = [message]
            data = preprocessing.text_Preprocessing(text)
            vect = cv.transform(data)
            my_prediction = clf.predict(vect)
        else:
            my_prediction=3
        
    return render_template('home.html',prediction = my_prediction)


if __name__ == '__main__':
	app.run(debug=True)

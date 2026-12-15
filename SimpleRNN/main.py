#Step 1 : IMport Libraries and Load the Model 

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence 
from tensorflow.keras.models import load_model

#Step2 : Load the model
word_index = imdb.get_word_index()
reverse_word_index = {value:key for (key,value) in word_index.items()}

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
model = load_model(BASE_DIR / "simple_rnn_imdb.h5")

#Step 3 : Helper function to preprocess the input
#function to decode reviews
def decode_review(encode_review):
    return ' '.join([reverse_word_index.get(i-3 , '?') for i in encoded_review])

#Fucntion to preprocess the user input
def preprocess_input(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word ,2) +3 for word in words] 
    padded_review = sequence.pad_sequences([encoded_review],maxlen=500)
    return padded_review

## Step 4 : Prediction function 

def predict_sentiment(text):
    preprocessed_input = preprocess_input(text)
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]


import streamlit as st
#streamlit app 
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict its sentiment (Positive or Negative).")

#User input
user_input = st.text_area("Movie Review", height=200)

if st.button("Predict Sentiment"):
    preprocessed_input = preprocess_input(user_input)

    ##Make prediction
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    #display the result
    st.write(f"Predicted Sentiment: {sentiment}")
    st.write(f"Prediction Confidence: {prediction[0][0]:.4f}")
else: 
    st.write("Please enter a movie review and click 'Predict Sentiment' to see the result.")
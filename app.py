from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb
import numpy as np

app = Flask(__name__)

# -----------------------------
# Load Trained RNN Model
# -----------------------------
model = tf.keras.models.load_model("imdb_rnn_model.h5")

# -----------------------------
# Load IMDB Word Index
# -----------------------------
word_index = imdb.get_word_index()

vocab_size = 10000     # Same as training
maxlen = 200           # Same as training sequence length

# -----------------------------
# Text Preprocessing Function
# -----------------------------
def preprocess_text(text):
    text = text.lower()
    words = text.split()
    sequence = []

    for word in words:
        if word in word_index and word_index[word] < vocab_size:
            sequence.append(word_index[word])
        else:
            sequence.append(0)   # Unknown words

    padded_sequence = pad_sequences([sequence], maxlen=maxlen)
    return padded_sequence


# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]

    processed_review = preprocess_text(review)

    prediction = model.predict(processed_review)[0][0]

    if prediction > 0.5:
        result = "Positive 😊"
    else:
        result = "Negative 😞"

    return render_template("index.html", prediction=result, review_text=review)


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
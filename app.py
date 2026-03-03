from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)
CORS(app)

# Sample training data
data = {
    "text": [
        "Congratulations you won a lottery",
        "Claim your free prize now",
        "Meeting at 5pm",
        "Project discussion tomorrow",
        "Win money instantly",
        "Are you coming to class?"
    ],
    "label": [1,1,0,0,1,0]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

model = MultinomialNB()
model.fit(X, df["label"])

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    message = data["message"]

    vector = vectorizer.transform([message])
    prediction = model.predict(vector)[0]
    probability = max(model.predict_proba(vector)[0]) * 100

    result = "Spam" if prediction == 1 else "Not Spam"

    received_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return jsonify({
        "result": result,
        "confidence": round(probability,2),
        "received_time": received_time
    })

if __name__ == "__main__":
    app.run()

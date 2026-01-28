from flask import Flask, request, jsonify
import xgboost as xgb
import pandas as pd
import numpy as np
from textblob import TextBlob

app = Flask(__name__)

# --- 1. MODEL INITIALIZATION (Running on Server Start) ---
raw_data = {
    'genre_affinity': [0.95, 0.10, 0.55, 0.90, 0.20, 0.85, 0.30, 0.98],
    'watch_percent': [98, 15, 60, 100, 25, 95, 40, 100],
    'sentiment_score': [0.9, -0.6, 0.1, 1.0, -0.5, 0.8, -0.2, 1.0],
    'actual_rating': [5.0, 1.0, 3.5, 4.8, 2.0, 4.5, 2.5, 5.0]
}
df_train = pd.DataFrame(raw_data)
X = df_train[['genre_affinity', 'watch_percent', 'sentiment_score']]
y = df_train['actual_rating']

# Train the model once so it's ready for requests
model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.08, max_depth=4)
model.fit(X, y)


# --- 2. THE API ENDPOINT ---
@app.route('/predict', methods=['POST'])
def predict_rating():
    # Get user data from POST request
    data = request.get_json()

    review = data.get('review_text', "")
    affinity = data.get('genre_affinity', 0.5)
    watch = data.get('watch_percent', 0)

    # NLP Processing
    sentiment = TextBlob(review).sentiment.polarity

    # Inference
    input_df = pd.DataFrame({
        'genre_affinity': [affinity],
        'watch_percent': [watch],
        'sentiment_score': [sentiment]
    })

    prediction = model.predict(input_df)[0]

    # Response
    return jsonify({
        'status': 'success',
        'input_received': {
            'review': review,
            'sentiment_score': round(float(sentiment), 2)
        },
        'predicted_rating': round(float(prediction), 2)
    })


if __name__ == '__main__':
    # Local server: http://127.0.0.1:5000
    app.run(debug=True)

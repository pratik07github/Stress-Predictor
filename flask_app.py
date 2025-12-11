from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load ML model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read user inputs
        age = float(request.form["age"])
        sleep_hours = float(request.form["sleep_hours"])
        screen_time_hours = float(request.form["screen_time_hours"])
        work_hours = float(request.form["work_hours"])
        exercise_min_week = float(request.form["exercise_min_week"])
        caffeine_mg_day = float(request.form["caffeine_mg_day"])
        social_hours_week = float(request.form["social_hours_week"])
        diet_score = float(request.form["diet_score"])
        alcohol_units_week = float(request.form["alcohol_units_week"])
        previous_mental_issues = int(request.form["previous_mental_issues"])

        # Convert to numpy array
        features = np.array([[age, sleep_hours, screen_time_hours,
                              work_hours, exercise_min_week,
                              caffeine_mg_day, social_hours_week,
                              diet_score, alcohol_units_week,
                              previous_mental_issues]])

        # Scale input
        features_scaled = scaler.transform(features)

        # ML Prediction
        prediction = model.predict(features_scaled)[0]

        # Force 0–100 range
        prediction = min(max(prediction, 0), 100)

        return render_template("result.html",
                               prediction_text=f"{prediction:.2f}")

    except Exception as e:
        return render_template("result.html",
                               prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)

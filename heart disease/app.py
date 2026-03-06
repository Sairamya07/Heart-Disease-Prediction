from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

# 🔥 Initialize Flask app
app = Flask(__name__)

# 🔥 Load saved model and scaler
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        age = float(data["age"])
        sex = int(data["sex"])
        cp = int(data["cp"])
        trestbps = float(data["trestbps"])
        chol = float(data["chol"])

        input_data = np.array([[age, sex, cp, trestbps, chol]])
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]
        result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"

        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)

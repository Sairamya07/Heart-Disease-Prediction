from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and preprocessing objects
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
ohe = joblib.load('ohe.pkl')

# Categorical columns
categorical_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.to_dict()
    df_input = pd.DataFrame([data])

    # Convert categorical values
    categorical_input = df_input[categorical_cols]
    categorical_transformed = ohe.transform(categorical_input)
    categorical_df = pd.DataFrame(categorical_transformed, columns=ohe.get_feature_names_out())

    df_input = df_input.drop(columns=categorical_cols)
    df_input = pd.concat([df_input, categorical_df], axis=1)

    # Scale numerical features
    df_input = scaler.transform(df_input)
    prediction = model.predict(df_input)[0]

    return jsonify({'predicted_price': prediction})

if __name__ == '__main__':
    app.run(debug=True)

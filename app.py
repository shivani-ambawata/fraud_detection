from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Trained model load karna
model = joblib.load('model/fraud_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        amount = float(request.form['amount'])
        time = float(request.form['time'])
        v1 = float(request.form['v1'])
        v2 = float(request.form['v2'])
        
        features = np.array([[amount, time, v1, v2]])
        prediction = model.predict(features)[0]
        
        if prediction == 1:
            result = "🚨 FRAUD TRANSACTION DETECTED!"
            color = "#dc3545"
        else:
            result = "✅ LEGITIMATE TRANSACTION (SAFE)"
            color = "#28a745"
            
        return render_template('index.html', prediction_text=result, color=color)

if __name__ == '__main__':
    app.run(debug=True)
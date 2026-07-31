import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("Training model...")
np.random.seed(42)
n_samples = 1000

# Sample Features
data = {
    'Amount': np.random.uniform(1, 1000, n_samples),
    'Time': np.random.uniform(0, 172800, n_samples),
    'V1': np.random.normal(0, 1, n_samples),
    'V2': np.random.normal(0, 1, n_samples),
    'Class': np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05])
}

df = pd.DataFrame(data)
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/fraud_model.pkl')
print("✅ Model Trained Successfully!")
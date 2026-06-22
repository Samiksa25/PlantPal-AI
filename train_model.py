import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

df = pd.read_csv("D:\Indoor plant Recommendation system\plants.csv")

print("Dataset loaded successfully!")
print(f"Total samples: {len(df)}")
print(f"Survival rate: {df['Survival'].mean():.2%}")
print(f"\nPlants in dataset: {df['Plant'].nunique()}")
print(df['Plant'].unique())

encoders = {}
categorical_columns = ['Plant', 'Light', 'Water', 'Humidity', 'Temperature', 'Soil']

df_encoded = df.copy()
for col in categorical_columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"\n{col} encoding: {dict(zip(le.classes_, range(len(le.classes_))))}")

feature_columns = ['Light', 'Water', 'Humidity', 'Temperature', 'Soil']
X = df_encoded[feature_columns]
y = df_encoded['Survival']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*50}")
print("MODEL TRAINING COMPLETE!")
print(f"{'='*50}")
print(f"Accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Will Not Survive', 'Will Survive']))

print("\nFeature Importance:")
for feature, importance in sorted(zip(feature_columns, model.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"  {feature}: {importance:.4f}")

with open('plant_model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'encoders': encoders,
        'feature_columns': feature_columns,
        'plants_data': df
    }, f)

print(f"\n{'='*50}")
print("Model and encoders saved to 'plant_model.pkl'")
print(f"{'='*50}")

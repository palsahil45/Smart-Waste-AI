import os
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from preprocess import preprocess_image

DATASET_PATH = "dataset"

X = []
y = []

for category in os.listdir(DATASET_PATH):
    folder = os.path.join(DATASET_PATH, category)

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        try:
            image = preprocess_image(path)
            X.append(image.flatten())
            y.append(category)
        except Exception:
            continue

if not X:
    print("Dataset mein images nahi mili.")
else:
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/waste_model.pkl")

    print("Model training completed!")
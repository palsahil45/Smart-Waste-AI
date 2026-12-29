import os
import uuid
import base64
import mimetypes
import joblib
import numpy as np

from flask import Flask, request, render_template_string
from werkzeug.utils import secure_filename
from src.preprocess import preprocess_image

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
MODEL_PATH = "models/waste_model.pkl"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = joblib.load(MODEL_PATH)

total_predictions = 0

# Recycling suggestions
suggestions = {
    "cardboard": "Keep cardboard clean and dry. Send it for paper recycling.",
    "glass": "Separate glass bottles and jars. Send them to a glass recycling centre.",
    "metal": "Collect metal cans and scrap separately for metal recycling.",
    "paper": "Keep paper dry and clean. Put it in paper recycling.",
    "plastic": "Clean plastic containers and send recyclable plastics for recycling.",
    "trash": "Dispose of non-recyclable waste safely according to local waste rules."
}

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Smart Waste AI Dashboard</title>

    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #edf7f0;
            color: #26352b;
        }

        header {
            background: #137a45;
            color: white;
            padding: 22px;
            text-align: center;
        }

        header h1 {
            margin: 0;
            font-size: 30px;
        }

        header p {
            margin-bottom: 0;
        }

        .container {
            max-width: 950px;
            margin: 35px auto;
            padding: 20px;
        }

        .dashboard {
            background: white;
            padding: 30px;
            border-radius: 18px;
            box-shadow: 0 5px 22px #cbd9ce;
        }

        .stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
            margin-bottom: 25px;
        }

        .stat-card {
            background: #e4f4e9;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }

        .stat-card h2 {
            color: #137a45;
            margin: 5px;
        }

        .upload {
            border: 2px dashed #55a979;
            padding: 30px 15px;
            border-radius: 14px;
            text-align: center;
        }

        input[type=file] {
            max-width: 100%;
            margin: 15px;
        }

        button {
            background: #137a45;
            color: white;
            border: none;
            padding: 14px 28px;
            border-radius: 9px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
        }

        button:hover {
            background: #095c31;
        }

        .result {
            margin-top: 30px;
            padding: 25px;
            background: #eff9f1;
            border-radius: 14px;
            text-align: center;
        }

        .result h2 {
            color: #137a45;
            font-size: 28px;
        }

        .preview {
            max-width: 280px;
            max-height: 250px;
            width: 100%;
            object-fit: contain;
            border-radius: 12px;
            margin: 15px auto;
        }

        .suggestion {
            background: white;
            padding: 18px;
            border-radius: 10px;
            margin-top: 15px;
            text-align: left;
        }

        .error {
            color: #c62828;
            margin-top: 20px;
            font-weight: bold;
        }

        footer {
            text-align: center;
            padding: 25px;
            color: #607568;
        }

        @media(max-width: 600px) {
            .container {
                margin: 15px auto;
                padding: 12px;
            }

            .dashboard {
                padding: 18px;
            }

            header h1 {
                font-size: 24px;
            }
        }
    </style>
</head>

<body>

<header>
    <h1>♻ Smart Waste AI</h1>
    <p>AI-Based Waste Classification System</p>
</header>

<div class="container">
    <div class="dashboard">

        <h2>Waste Management Dashboard</h2>

        <div class="stats">
            <div class="stat-card">
                <h2>6</h2>
                <p>Waste Categories</p>
            </div>

            <div class="stat-card">
                <h2>{{ total }}</h2>
                <p>Predictions This Session</p>
            </div>
        </div>

        <div class="upload">
            <h3>Upload Waste Image</h3>

            <p>Select a JPG, JPEG or PNG image</p>

            <form method="POST" enctype="multipart/form-data">
                <input
                    type="file"
                    name="image"
                    accept=".jpg,.jpeg,.png"
                    required
                >

                <br>

                <button type="submit">
                    ♻ Predict Waste
                </button>
            </form>
        </div>

        {% if result %}

        <div class="result">

            <h2>Prediction Result</h2>

            {% if preview %}
                <img class="preview"
                     src="data:{{ mime }};base64,{{ preview }}"
                     alt="Uploaded waste image">
            {% endif %}

            <h2>{{ result }}</h2>

            {% if confidence is not none %}
                <h3>AI Confidence: {{ confidence }}%</h3>
                <p>Model probability for the predicted category.</p>
            {% else %}
                <p>Confidence score is not available for this model.</p>
            {% endif %}

            <div class="suggestion">
                <h3>♻ Recycling Suggestion</h3>
                <p>{{ suggestion }}</p>
            </div>

        </div>

        {% endif %}

        {% if error %}
            <p class="error">{{ error }}</p>
        {% endif %}

    </div>
</div>

<footer>
    Smart Waste AI | Making Our Planet Cleaner 🌱
</footer>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    global total_predictions

    result = None
    confidence = None
    suggestion = None
    preview = None
    mime = None
    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or file.filename == "":
            error = "Please select an image."

        else:

            filename = secure_filename(file.filename)
            extension = os.path.splitext(filename)[1].lower()

            if extension not in [".jpg", ".jpeg", ".png"]:
                error = "Please upload a JPG, JPEG or PNG image."

            else:

                path = os.path.join(
                    UPLOAD_FOLDER,
                    str(uuid.uuid4()) + extension
                )

                try:

                    file.save(path)

                    with open(path, "rb") as image_file:
                        preview = base64.b64encode(
                            image_file.read()
                        ).decode("utf-8")

                    mime = mimetypes.guess_type(path)[0] or "image/jpeg"

                    image = preprocess_image(path)
                    features = np.asarray(image).flatten()

                    prediction = model.predict([features])[0]

                    result = str(prediction).strip().lower()

                    # Actual model probability, if supported
                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba([features])[0]
                        confidence = round(float(np.max(probabilities)) * 100, 2)

                    suggestion = suggestions.get(
                        result,
                        "Please dispose of this waste according to local waste rules."
                    )

                    total_predictions += 1

                except Exception as e:
                    error = "Prediction error: " + str(e)

                finally:

                    if os.path.exists(path):
                        os.remove(path)

    return render_template_string(
        HTML,
        result=result,
        confidence=confidence,
        suggestion=suggestion,
        preview=preview,
        mime=mime,
        error=error,
        total=total_predictions
    )


if __name__ == "__main__":
    app.run(debug=True)
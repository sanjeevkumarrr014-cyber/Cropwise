import csv
import math
import os
from pathlib import Path

from flask import Flask, render_template, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Crop_recommendation.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}

app = Flask(__name__)


def load_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            "Crop_recommendation.csv is missing. Place it beside app.py."
        )

    features = []
    labels = []
    with DATASET_PATH.open(newline="", encoding="utf-8-sig") as dataset:
        reader = csv.DictReader(dataset)
        missing_columns = set(FEATURES + ["label"]) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Dataset is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                values = [float(row[name]) for name in FEATURES]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid numeric value in dataset row {line_number}."
                ) from error
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite value in dataset row {line_number}.")
            label = (row.get("label") or "").strip()
            if not label:
                raise ValueError(f"Missing crop label in dataset row {line_number}.")
            features.append(values)
            labels.append(label)

    if not features:
        raise ValueError("The crop dataset has no data rows.")
    return features, labels


def train_model():
    features, labels = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    validation_model = RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    )
    validation_model.fit(x_train, y_train)
    validation_accuracy = accuracy_score(y_test, validation_model.predict(x_test))

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(features, labels)
    ranges = {
        name: (
            min(row[index] for row in features),
            max(row[index] for row in features),
        )
        for index, name in enumerate(FEATURES)
    }
    return model, ranges, validation_accuracy


model, FEATURE_RANGES, VALIDATION_ACCURACY = train_model()


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    values = {}

    if request.method == "POST":
        try:
            input_values = []
            for name in FEATURES:
                raw_value = request.form.get(name, "").strip()
                if not raw_value:
                    raise ValueError(f"Enter a value for {FEATURE_LABELS[name]}.")
                try:
                    value = float(raw_value)
                except ValueError as conversion_error:
                    raise ValueError(
                        f"Enter a valid number for {FEATURE_LABELS[name]}."
                    ) from conversion_error
                if not math.isfinite(value):
                    raise ValueError(f"Enter a finite number for {FEATURE_LABELS[name]}.")
                minimum, maximum = FEATURE_RANGES[name]
                if value < minimum or value > maximum:
                    raise ValueError(
                        f"{FEATURE_LABELS[name]} must be between "
                        f"{minimum:g} and {maximum:g}, based on the dataset."
                    )
                values[name] = raw_value
                input_values.append(value)

            probabilities = model.predict_proba([input_values])[0]
            ranked = sorted(
                zip(model.classes_, probabilities),
                key=lambda item: item[1],
                reverse=True,
            )
            result = {
                "crop": ranked[0][0],
                "confidence": ranked[0][1] * 100,
                "alternatives": [
                    {"crop": crop, "confidence": probability * 100}
                    for crop, probability in ranked[1:3]
                ],
            }
        except ValueError as validation_error:
            error = str(validation_error)

    return render_template(
        "index.html",
        features=FEATURES,
        feature_labels=FEATURE_LABELS,
        feature_ranges=FEATURE_RANGES,
        values=values,
        error=error,
        result=result,
        validation_accuracy=VALIDATION_ACCURACY * 100,
    )


if __name__ == "__main__":
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import pickle

RANDOM_STATE = 42

ONEHOT_COLUMNS = [
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]


MODELS_PATH = os.path.join(os.curdir, "models")
ONEHOT_MODEL_PATH = os.path.join(MODELS_PATH, "onehot.pkl")
MODEL_PATH = os.path.join(MODELS_PATH, "model.pkl")


def main() -> None:
    os.makedirs(MODELS_PATH, exist_ok=True)

    X = pd.DataFrame(
        [
            [
                "x",
                "s",
                "n",
                "t",
                "p",
                "f",
                "c",
                "n",
                "k",
                "e",
                "e",
                "s",
                "s",
                "w",
                "w",
                "p",
                "w",
                "o",
                "p",
                "k",
                "s",
                "u",
            ]
        ],
        columns=ONEHOT_COLUMNS,
    )

    with open(ONEHOT_MODEL_PATH, "rb") as f:
        one_hot_encoder = pickle.load(f)

    X_normalized = pd.DataFrame(
        one_hot_encoder.transform(X[ONEHOT_COLUMNS]),
        columns=one_hot_encoder.get_feature_names_out(ONEHOT_COLUMNS),
    )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    prediction = model.predict(X_normalized)
    probability = model.predict_proba(X_normalized)

    print(f"Predito: {prediction[0]}")
    print(f"Probabilidade: {np.max(probability[0]) * 100:0.2f}%")


if __name__ == "__main__":
    main()

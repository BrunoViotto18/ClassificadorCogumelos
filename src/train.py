import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import pickle

from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import RandomizedSearchCV, cross_validate, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier


RANDOM_STATE = 42

DATASET_PATH = os.path.join(os.path.curdir, 'datasets', 'mushroom.csv')
COLUMNS = [
    "mushroom_type",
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
CLASS_COLUMN = "mushroom_type"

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

TEST_SIZE = 0.3


def main() -> None:
    os.makedirs(MODELS_PATH, exist_ok=True)

    df = pd.read_csv(DATASET_PATH, sep=';')

    X = df.drop(columns=[CLASS_COLUMN])
    Y = df[CLASS_COLUMN]

    # substitutes '?' by 'b', the majority class
    majority = X["stalk-root"][X["stalk-root"] != "?"].value_counts().sort_values().keys()[-1]
    X[X["stalk-root"] == "?"] = majority

    one_hot_encoder = OneHotEncoder(sparse_output=False)
    X_normalized = pd.DataFrame(
        one_hot_encoder.fit_transform(X[ONEHOT_COLUMNS]),
        columns=one_hot_encoder.get_feature_names_out(ONEHOT_COLUMNS),
    )

    with open(ONEHOT_MODEL_PATH, "wb") as f:
        pickle.dump(one_hot_encoder, f)

    balancer = SMOTE(random_state=RANDOM_STATE)
    X_balanced, Y_balanced = balancer.fit_resample(X_normalized, Y)

    n_estimators = [int(x) for x in np.linspace(start=10, stop=100, num=10)]
    criterion = ["gini", "entropy"]
    min_samples_split = [int(x) for x in np.linspace(start=2, stop=10, num=2)]
    max_depth = [int(x) for x in np.linspace(start=10, stop=100, num=20)]
    max_features = ["sqrt", "log2"]

    forest_parameter_map = {
        "n_estimators": n_estimators,
        "criterion": criterion,
        "min_samples_split": min_samples_split,
        "max_depth": max_depth,
        "max_features": max_features,
    }

    models = [
        (
            "Random Forest",
            RandomForestClassifier(random_state=RANDOM_STATE),
            forest_parameter_map,
            MODEL_PATH,
        ),
    ]

    from pprint import pprint

    for model_name, model, parameter_map, model_path in models:

        print(f"Treinando modelo: {model_name}")

        hyper_parameters = RandomizedSearchCV(
            estimator=model,
            param_distributions=parameter_map,
            n_iter=10,
            cv=3,
            n_jobs=1,
            verbose=1,
        )

        hyper_parameters.fit(X_balanced, Y_balanced)

        print("Melhores parametros:")
        pprint(hyper_parameters.best_params_)

        model = hyper_parameters.best_estimator_

        scoring = ["accuracy", "f1_macro"]
        scores_cross = cross_validate(
            model,
            X_normalized,
            np.array(Y),
            scoring=scoring,
            n_jobs=1,
            cv=10,
            verbose=1,
        )

        print("Resultado do cross vall:", scores_cross)
        print("Acurácia:", scores_cross["test_accuracy"].mean())
        print("F1 Score:", scores_cross["test_f1_macro"].mean())
        print()

        model = hyper_parameters.best_estimator_

        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        Y_predict = model.predict(X_normalized)

        labels = np.sort(Y.unique())
        cm = confusion_matrix(Y, Y_predict, labels=labels)

        accuracy = accuracy_score(Y, Y_predict)
        print(f"Acurácia global: {accuracy * 100:.2f}%")

        total = cm.sum()

        print("Métricas por classe:")
        for i, label in enumerate(labels):
            TP = cm[i, i]
            FN = cm[i, :].sum() - TP
            FP = cm[:, i].sum() - TP
            TN = total - TP - FN - FP

            sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
            specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

            print(f"Classe {label}:")
            print(f"  Sensibilidade: {sensitivity * 100:.2f}%")
            print(f"  Especificidade: {specificity * 100:.2f}%")

        f1_micro = f1_score(Y, Y_predict, average="micro")
        print(f"F1-score micro: {f1_micro * 100:.2f}%")

        f1_macro = f1_score(Y, Y_predict, average="macro")
        print(f"F1-score macro: {f1_macro * 100:.2f}%")

        f1_weighted = f1_score(Y, Y_predict, average="weighted")
        print(f"F1-score weighted: {f1_weighted * 100:.2f}%")

        ConfusionMatrixDisplay.from_estimator(model, X_normalized, Y)
        plt.show()


if __name__ == "__main__":
    main()

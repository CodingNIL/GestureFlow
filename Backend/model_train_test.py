"""Train and evaluate GestureFlow on ordered 122-feature merged CSVs.

Keep the original observed hand side and orientation throughout training and
prediction. Only training-fitted scaling and categorical encoding are applied.
"""

import argparse
from pathlib import Path
import re
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", nargs="?", help="Merged training CSV")
    parser.add_argument("test", nargs="?", help="Merged evaluation CSV")
    args = parser.parse_args()
    if bool(args.train) != bool(args.test):
        parser.error("provide both training and evaluation CSV paths")

    try:
        train = args.train or input("Enter TRAINING CSV path: ")
        test = args.test or input("Enter TESTING CSV path: ")
        # Wait until the paths are entered before importing the ML stack.
        # The package import also gives the saved classifier a stable name.
        print("Loading training libraries...", flush=True)
        from Backend.model_train_test import train_and_test

        train_and_test(train, test)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"MODEL TRAIN/TEST FAILED: {exc}") from None
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("Cancelled.") from None


if __name__ == "__main__":
    if not __package__:
        # Keep the package name stable for saved models.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
    raise SystemExit(0)

from Backend.merge_dataset import FEATURE_COLUMNS

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


PROJECT_FOLDER = Path(__file__).resolve().parent
LABEL_COLUMN = "label"
SCHEMA = "Collection (122 features)"
REJECTED = -1
CATEGORICAL_COLUMNS = [
    "LT", "LI", "LM", "LR", "LL",
    "Left_Orientation", "Left_Hand_Position",
    "RT", "RI", "RM", "RR", "RL",
    "Right_Orientation", "Right_Hand_Position",
]

# Keep the tanh MLP architecture and optimizer. Use the regularization
# setting that performed best on the 122-feature benchmark.
MODEL_PARAMS = {
    "hidden_layer_sizes": (128, 64, 32),
    "activation": "tanh",
    "solver": "adam",
    "alpha": 0.0001,
    "batch_size": 32,
    "learning_rate_init": 0.001,
    "tol": 0.00003,
    "max_iter": 500,
    "random_state": 42,
    "early_stopping": False,
}


HAND_COORDS = [
    [f"{side}{axis}{i}" for i in range(21) for axis in "xy"]
    for side in "LR"
]


def hand_patterns(frame):
    """Report observed presence as 0=neither, 1=left, 2=right, 3=both."""
    left, right = [
        frame[columns].fillna(0).ne(0).any(axis=1).to_numpy(dtype=int)
        for columns in HAND_COORDS
    ]
    return left + 2 * right


class GestureFlowModel:
    """The classifier with an observed-hand compatibility check."""

    def __init__(self, estimator, hand_support):
        self.estimator = estimator
        self.hand_support = hand_support
        self.classes_ = estimator.classes_

    def predict_proba(self, frame):
        features = frame[FEATURE_COLUMNS].copy()
        for column in CATEGORICAL_COLUMNS:
            features[column] = features[column].map(category_text)
        return self.estimator.predict_proba(features)

    def predict(self, frame):
        winners = self.predict_proba(frame).argmax(axis=1)
        supported = self.hand_support[hand_patterns(frame), winners]
        # Count an incompatible prediction as an error. Do not reroute the
        # sample to a different letter, reflect landmarks, or swap hand slots.
        return np.where(supported, self.classes_[winners], REJECTED)


def resolve_csv_path(raw):
    path_text = str(raw).strip().strip('"').strip("'").strip()
    if not path_text:
        raise ValueError("A CSV path cannot be empty.")
    path = Path(path_text).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise FileNotFoundError(f"CSV not found: {path}")
    return path


def category_text(value):
    """Use consistent categorical representation for 0/1/2 and F/B/S."""
    if pd.isna(value):
        return "Missing"
    if isinstance(value, (int, float, np.integer, np.floating)):
        if float(value).is_integer():
            return str(int(value))
        return str(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "na", "null"}:
        return "Missing"
    if re.fullmatch(r"[012](?:\.0+)?", text):
        return text[0]
    return text.upper() if text.upper() in {"F", "B", "S"} else text


def load_merged_csv(path):
    """Return (in-memory DataFrame, schema name, ordered feature list)."""
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if frame.empty:
        raise ValueError(f"This merged CSV is empty: {path}")
    if list(frame.columns) != FEATURE_COLUMNS + [LABEL_COLUMN]:
        raise ValueError(
            f"Invalid merged CSV schema: {path}. "
            "Run merge_dataset.py to produce the 122 ordered features and label."
        )
    columns = FEATURE_COLUMNS

    if frame[LABEL_COLUMN].isna().any():
        raise ValueError(f"One or more rows have no alphabet label in {path}")
    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].astype(str).str.strip().str.upper()
    invalid = sorted(set(frame[LABEL_COLUMN]) - set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    if invalid:
        raise ValueError(f"Invalid alphabet labels in {path}: {invalid}")

    numeric_columns = [column for column in columns if column not in CATEGORICAL_COLUMNS]
    for column in numeric_columns:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric feature {column} in {path}") from exc
        if np.isinf(frame[column].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite value in {column} of {path}")

    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].map(category_text)

    return frame, SCHEMA, columns


def build_model(feature_columns):
    numeric_columns = [c for c in feature_columns if c not in CATEGORICAL_COLUMNS]
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numerical, numeric_columns),
        ("cat", categorical, CATEGORICAL_COLUMNS),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", MLPClassifier(**MODEL_PARAMS)),
    ])


def username_from_csv(path):
    stem = Path(path).stem
    if stem.lower().endswith("_merged"):
        stem = stem[:-len("_merged")]
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .") or "Unknown"


def create_result_folder(train_user, test_user):
    base = f"GestureFlow_train({train_user})_test({test_user})_result"
    for index in range(10000):
        folder = PROJECT_FOLDER / (base if index == 0 else f"{base}_{index}")
        try:
            folder.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return folder
    raise RuntimeError("Could not create a unique training result folder.")


def save_confusion_plot(truth, predicted, classes, path, train_user, test_user):
    import matplotlib
    matplotlib.use("Agg")  # Save figures without a graphical display.
    import matplotlib.pyplot as plt
    import seaborn as sns

    labels = list(range(len(classes)))
    has_rejections = (predicted == REJECTED).any()
    predicted_classes = classes + (["Rejected"] if has_rejections else [])
    matrix_labels = labels + ([REJECTED] if has_rejections else [])
    cm = confusion_matrix(truth, predicted, labels=matrix_labels)[:len(classes)]
    fig, axis = plt.subplots(
        figsize=(max(9, 0.55 * len(predicted_classes)), max(7, 0.48 * len(classes)))
    )
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=axis,
        xticklabels=predicted_classes, yticklabels=classes,
    )
    axis.set_xlabel("Predicted alphabet")
    axis.set_ylabel("Actual alphabet")
    axis.set_title(f"GestureFlow - Confusion Matrix\nTrain: {train_user} | Test: {test_user}")
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def train_and_test(train_path, test_path):
    train_path = resolve_csv_path(train_path)
    test_path = resolve_csv_path(test_path)
    if train_path.samefile(test_path):
        raise ValueError("Training and evaluation need separate recordings and CSV files.")
    train, train_schema, features = load_merged_csv(train_path)
    test, _, _ = load_merged_csv(test_path)

    train_labels = set(train[LABEL_COLUMN])
    if len(train_labels) < 2:
        raise ValueError("Training needs at least two alphabet classes. Merge more alphabet CSV files.")
    missing = sorted(set(test[LABEL_COLUMN]) - train_labels)
    if missing:
        raise ValueError(f"TEST contains letters not present in TRAIN: {missing}")
    numeric_count = len(features) - len(CATEGORICAL_COLUMNS)
    print("\n" + "=" * 70)
    print("GESTUREFLOW - HANDEDNESS-PRESERVING TRAIN & TEST")
    print(f"Training CSV : {train_path} ({len(train)} rows)")
    print(f"Testing CSV  : {test_path} ({len(test)} rows)")
    print(f"Feature layout: {train_schema}")
    print(f"Numerical: {numeric_count} | Categorical: {len(CATEGORICAL_COLUMNS)}")
    print(f"MLP: {MODEL_PARAMS['hidden_layer_sizes']}, {MODEL_PARAMS['activation']}, "
          f"Adam, alpha = {MODEL_PARAMS['alpha']}, maximum iterations = {MODEL_PARAMS['max_iter']}")
    print("=" * 70)

    X_train, X_test = train[features], test[features]
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train[LABEL_COLUMN])
    y_test = label_encoder.transform(test[LABEL_COLUMN])
    classes = label_encoder.classes_.tolist()

    patterns = hand_patterns(X_train)
    if (patterns == 0).any():
        raise ValueError("Training contains a row with no observed hand landmarks.")
    hand_support = np.zeros((4, len(classes)), dtype=bool)
    hand_support[patterns, y_train] = True

    with threadpool_limits(limits=1):
        estimator = build_model(features).fit(X_train, y_train)
        model = GestureFlowModel(estimator, hand_support)
        predictions = model.predict(X_test)

    rejected = int((predictions == REJECTED).sum())
    score = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, labels=np.arange(len(classes)),
        target_names=classes, digits=4, zero_division=0,
    )
    print(f"\nTEST ACCURACY: {score * 100:.4f}% ({int((predictions == y_test).sum())}/{len(test)})")
    print(f"Rejected hand patterns (counted as errors): {rejected}\n")
    print(report)

    train_user = username_from_csv(train_path)
    test_user = username_from_csv(test_path)
    output = create_result_folder(train_user, test_user)

    matrix_file = output / "confusion_matrix.png"
    report_file = output / "classification_report.txt"
    predictions_file = output / "test_predictions.csv"
    model_file = output / "isl_mlp_model.joblib"
    encoder_file = output / "label_encoder.joblib"
    config_file = output / "model_configuration.txt"

    save_confusion_plot(y_test, predictions, classes, matrix_file, train_user, test_user)
    report_file.write_text(
        "GestureFlow - MLP TRAIN AND TEST VERSION 7\n" + "=" * 70 + "\n\n"
        + f"Training dataset: {train_path}\nTesting dataset: {test_path}\n"
        + f"Training user: {train_user}\nTesting user: {test_user}\n"
        + f"Training rows: {len(train)}\nTesting rows: {len(test)}\n"
        + f"Schema: {train_schema}\nTest accuracy: {100 * score:.4f}%\n"
        + f"Rejected hand patterns (counted as errors): {rejected}\n\n"
        + "Classification report\n" + "=" * 70 + "\n" + report,
        encoding="utf-8",
    )

    test_predictions = test.copy()
    predicted_labels = np.full(len(predictions), "Rejected", dtype=object)
    accepted = predictions != REJECTED
    predicted_labels[accepted] = label_encoder.inverse_transform(predictions[accepted])
    test_predictions["predicted_label"] = predicted_labels
    test_predictions.to_csv(predictions_file, index=False)

    joblib.dump(model, model_file)
    joblib.dump(label_encoder, encoder_file)
    config_file.write_text(
        "GestureFlow - MLP MODEL CONFIGURATION V7\n" + "=" * 70 + "\n\n"
        + f"Training CSV: {train_path}\nTesting CSV: {test_path}\n"
        + f"Training user: {train_user}\nTesting user: {test_user}\n"
        + f"Schema: {train_schema}\nFeatures: {len(features)}\n"
        + f"Numeric features: {numeric_count}\n"
        + f"Categorical features: {len(CATEGORICAL_COLUMNS)}\n"
        + f"Trained labels: {', '.join(classes)}\n"
        + "Handedness: observed slots only; incompatible predictions are rejected.\n\n"
        + "\n".join(f"{name}: {value}" for name, value in MODEL_PARAMS.items()) + "\n",
        encoding="utf-8",
    )

    print("\nResults saved (input CSV files unchanged):")
    print(f"  {output}")
    for p in (model_file, encoder_file, matrix_file, report_file, predictions_file, config_file):
        print(f"  - {p.name}")
    return output, score



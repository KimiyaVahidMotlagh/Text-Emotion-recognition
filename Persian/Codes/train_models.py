
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from pathlib import Path
from datetime import datetime

from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    accuracy_score,
    classification_report,
    average_precision_score
)

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = PROJECT_ROOT / "features" / "classical"

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "splits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "classical"
    / "feature_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLUMNS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

FEATURE_SETS = [
    "word",
    "char",
    "char_wb",
    "word_char",
    "word_char_wb"
]

RANDOM_STATE = 42

# Save trained models?
# False: save metrics, predictions and scores only.
# True: also save all 15 trained models.
SAVE_MODELS = False

# Resume completed experiments automatically.
RESUME_COMPLETED = True


# ============================================================
# 2. FIXED MODEL CONFIGURATIONS
# ============================================================

SVM_PARAMS = {
    "C": 0.05,
    "class_weight": "balanced",
    "dual": True,
    "loss": "hinge"
}

RF_PARAMS = {
    "n_estimators": 600,
    "min_samples_split": 2,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "max_depth": 40,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

XGB_PARAMS = {
    "subsample": 1.0,
    "reg_lambda": 1,
    "n_estimators": 600,
    "min_child_weight": 3,
    "max_depth": 5,
    "learning_rate": 0.1,
    "gamma": 0.3,
    "colsample_bytree": 0.9,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 0
}


# ============================================================
# 3. LOAD LABELS AND TEST METADATA
# ============================================================

print("=" * 75)
print("LOADING LABELS AND TEST METADATA")
print("=" * 75)

Y_TRAIN = np.load(
    FEATURE_DIR / "labels" / "y_train.npy"
)

Y_VALIDATION = np.load(
    FEATURE_DIR / "labels" / "y_validation.npy"
)

Y_TEST = np.load(
    FEATURE_DIR / "labels" / "y_test.npy"
)

train_df = pd.read_csv(
    SPLIT_DIR / "train.csv"
)

validation_df = pd.read_csv(
    SPLIT_DIR / "validation.csv"
)

test_df = pd.read_csv(
    SPLIT_DIR / "test.csv"
)

print("Train labels:", Y_TRAIN.shape)
print("Validation labels:", Y_VALIDATION.shape)
print("Test labels:", Y_TEST.shape)

print("\nTest source distribution:")

if "source" in test_df.columns:

    print(
        test_df["source"]
        .value_counts(dropna=False)
        .to_string()
    )

else:

    print("WARNING: 'source' column not found.")
    print("Source-specific metrics will be skipped.")


# ============================================================
# 4. VALIDATE DATA
# ============================================================

if Y_TRAIN.shape[0] != len(train_df):
    raise ValueError("Train label/data row mismatch.")

if Y_VALIDATION.shape[0] != len(validation_df):
    raise ValueError("Validation label/data row mismatch.")

if Y_TEST.shape[0] != len(test_df):
    raise ValueError("Test label/data row mismatch.")

if Y_TRAIN.shape[1] != len(LABEL_COLUMNS):
    raise ValueError("Unexpected number of labels.")

if not np.isin(Y_TRAIN, [0, 1]).all():
    raise ValueError("Train labels must be binary.")

if not np.isin(Y_TEST, [0, 1]).all():
    raise ValueError("Test labels must be binary.")

print("\nData validation passed.")


# ============================================================
# 5. MODEL FACTORY
# ============================================================

def create_model(model_name):

    if model_name == "SVM":

        base_estimator = LinearSVC(
            **SVM_PARAMS,
            random_state=RANDOM_STATE
        )

    elif model_name == "RandomForest":

        base_estimator = RandomForestClassifier(
            **RF_PARAMS
        )

    elif model_name == "XGBoost":

        base_estimator = XGBClassifier(
            **XGB_PARAMS
        )

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    model = OneVsRestClassifier(
        estimator=base_estimator,
        n_jobs=1
    )

    return model


# ============================================================
# 6. PREDICTION SCORE FUNCTION
# ============================================================

def get_prediction_scores(model, X, model_name):

    if model_name == "SVM":

        scores = model.decision_function(X)

    else:

        scores = model.predict_proba(X)

    scores = np.asarray(scores)

    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)

    if scores.shape[1] != len(LABEL_COLUMNS):

        raise ValueError(
            f"Unexpected score shape: {scores.shape}"
        )

    return scores


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred, scores):

    metrics = {}

    metrics["micro_precision"] = precision_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    metrics["micro_recall"] = recall_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    metrics["micro_f1"] = f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    metrics["macro_precision"] = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    metrics["macro_recall"] = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    metrics["macro_f1"] = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    metrics["weighted_f1"] = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    metrics["samples_f1"] = f1_score(
        y_true,
        y_pred,
        average="samples",
        zero_division=0
    )

    metrics["hamming_loss"] = hamming_loss(
        y_true,
        y_pred
    )

    metrics["subset_accuracy"] = accuracy_score(
        y_true,
        y_pred
    )

    metrics["micro_average_precision"] = (
        average_precision_score(
            y_true,
            scores,
            average="micro"
        )
    )

    metrics["macro_average_precision"] = (
        average_precision_score(
            y_true,
            scores,
            average="macro"
        )
    )

    return metrics


# ============================================================
# 8. SOURCE-SPECIFIC EVALUATION
# ============================================================

def calculate_source_metrics(
    y_true,
    y_pred,
    scores,
    source_values
):

    source_results = {}

    if source_values is None:
        return source_results

    source_values = np.asarray(source_values)

    for source_name in pd.Series(source_values).dropna().unique():

        mask = source_values == source_name

        if mask.sum() == 0:
            continue

        source_metrics = calculate_metrics(
            y_true[mask],
            y_pred[mask],
            scores[mask]
        )

        source_metrics["sample_count"] = int(mask.sum())

        source_results[str(source_name)] = source_metrics

    return source_results


# ============================================================
# 9. EXPERIMENT RUNNER
# ============================================================

def run_experiment(model_name, feature_name):

    experiment_name = (
        f"{model_name}_{feature_name}"
    )

    experiment_dir = OUTPUT_DIR / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = experiment_dir / "metrics.json"
    prediction_path = experiment_dir / "predictions.npy"
    scores_path = experiment_dir / "scores.npy"

    model_path = experiment_dir / "model.joblib"

    # --------------------------------------------------------
    # Resume check
    # --------------------------------------------------------

    if RESUME_COMPLETED:

        required_files = [
            metrics_path,
            prediction_path,
            scores_path
        ]

        if all(path.exists() for path in required_files):

            print(
                f"\n[SKIPPED] {experiment_name} "
                f"- already completed."
            )

            with open(metrics_path, "r", encoding="utf-8") as file:
                return json.load(file)

    print("\n" + "=" * 75)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 75)

    experiment_start = time.time()

    # --------------------------------------------------------
    # Load sparse matrices
    # --------------------------------------------------------

    feature_path = FEATURE_DIR / feature_name

    train_path = feature_path / "X_train.npz"
    test_path = feature_path / "X_test.npz"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    X_train = sp.load_npz(train_path).tocsr()
    X_test = sp.load_npz(test_path).tocsr()

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    if X_train.shape[0] != Y_TRAIN.shape[0]:
        raise ValueError("Train matrix row mismatch.")

    if X_test.shape[0] != Y_TEST.shape[0]:
        raise ValueError("Test matrix row mismatch.")

    print(
        f"Train matrix memory: "
        f"{(X_train.data.nbytes + X_train.indices.nbytes + X_train.indptr.nbytes) / (1024 ** 2):.2f} MB"
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = create_model(model_name)

    print("\nModel parameters:")

    if model_name == "SVM":
        print(SVM_PARAMS)

    elif model_name == "RandomForest":
        print(RF_PARAMS)

    else:
        print(XGB_PARAMS)

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\nTRAINING STARTED")

    training_start = time.time()

    model.fit(
        X_train,
        Y_TRAIN
    )

    training_time = time.time() - training_start

    print(
        f"\nTraining completed in "
        f"{training_time / 60:.2f} minutes"
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print("\nGENERATING PREDICTIONS")

    prediction_start = time.time()

    y_pred = model.predict(X_test)

    y_scores = get_prediction_scores(
        model,
        X_test,
        model_name
    )

    prediction_time = time.time() - prediction_start

    y_pred = np.asarray(y_pred, dtype=np.int8)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    print("\nCALCULATING METRICS")

    metrics = calculate_metrics(
        Y_TEST,
        y_pred,
        y_scores
    )

    metrics["model"] = model_name
    metrics["feature_set"] = feature_name

    metrics["training_time_seconds"] = training_time
    metrics["prediction_time_seconds"] = prediction_time

    metrics["train_samples"] = int(X_train.shape[0])
    metrics["test_samples"] = int(X_test.shape[0])
    metrics["feature_count"] = int(X_train.shape[1])

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        Y_TEST,
        y_pred,
        target_names=LABEL_COLUMNS,
        output_dict=True,
        zero_division=0
    )

    metrics["classification_report"] = report

    # --------------------------------------------------------
    # Per-label metrics
    # --------------------------------------------------------

    per_label = {}

    for index, label in enumerate(LABEL_COLUMNS):

        per_label[label] = {

            "precision": precision_score(
                Y_TEST[:, index],
                y_pred[:, index],
                zero_division=0
            ),

            "recall": recall_score(
                Y_TEST[:, index],
                y_pred[:, index],
                zero_division=0
            ),

            "f1": f1_score(
                Y_TEST[:, index],
                y_pred[:, index],
                zero_division=0
            ),

            "average_precision": average_precision_score(
                Y_TEST[:, index],
                y_scores[:, index]
            ),

            "positive_samples": int(
                Y_TEST[:, index].sum()
            )
        }

    metrics["per_label"] = per_label

    # --------------------------------------------------------
    # Source-specific metrics
    # --------------------------------------------------------

    if "source" in test_df.columns:

        metrics["source_metrics"] = calculate_source_metrics(
            Y_TEST,
            y_pred,
            y_scores,
            test_df["source"].values
        )

    else:

        metrics["source_metrics"] = {}

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    np.save(
        prediction_path,
        y_pred
    )

    np.save(
        scores_path,
        y_scores
    )

    if SAVE_MODELS:

        print("\nSaving model...")

        joblib.dump(
            model,
            model_path,
            compress=3
        )

    metrics["total_experiment_time_seconds"] = (
        time.time() - experiment_start
    )

    metrics["completed_at"] = datetime.now().isoformat()

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4
        )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print("\n" + "-" * 65)
    print("TEST RESULTS")
    print("-" * 65)

    for metric_name in [
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "hamming_loss",
        "subset_accuracy",
        "micro_average_precision",
        "macro_average_precision"
    ]:

        print(
            f"{metric_name:30s}: "
            f"{metrics[metric_name]:.5f}"
        )

    print("\nPER-LABEL RESULTS")

    for label, values in per_label.items():

        print(
            f"{label:12s} | "
            f"P={values['precision']:.4f} | "
            f"R={values['recall']:.4f} | "
            f"F1={values['f1']:.4f} | "
            f"AP={values['average_precision']:.4f}"
        )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            Y_TEST,
            y_pred,
            target_names=LABEL_COLUMNS,
            zero_division=0
        )
    )

    print(
        f"\nExperiment completed: {experiment_name}"
    )

    print(
        f"Total time: "
        f"{metrics['total_experiment_time_seconds'] / 60:.2f} minutes"
    )

    print(f"Saved to: {experiment_dir}")

    return metrics


# ============================================================
# 10. RUN ALL 15 EXPERIMENTS
# ============================================================

print("\n" + "=" * 75)
print("STARTING ALL MODEL-FEATURE EXPERIMENTS")
print("=" * 75)

print("Models: SVM, RandomForest, XGBoost")
print("Feature sets:", FEATURE_SETS)
print("Total experiments:", 15)

print("\nAll model hyperparameters are fixed.")

overall_start = time.time()

all_results = []

MODEL_NAMES = [
    "SVM",
    "RandomForest",
    "XGBoost"
]

for model_name in MODEL_NAMES:

    for feature_name in FEATURE_SETS:

        result = run_experiment(
            model_name,
            feature_name
        )

        all_results.append(result)


# ============================================================
# 11. CREATE COMPARISON TABLE
# ============================================================

print("\n" + "=" * 75)
print("CREATING FINAL COMPARISON")
print("=" * 75)

summary_columns = [
    "model",
    "feature_set",
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "hamming_loss",
    "subset_accuracy",
    "micro_average_precision",
    "macro_average_precision",
    "training_time_seconds"
]

summary_rows = []

for result in all_results:

    row = {}

    for column in summary_columns:

        row[column] = result.get(column)

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df = summary_df.sort_values(
    by="macro_f1",
    ascending=False
)

summary_path = OUTPUT_DIR / "all_experiments_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nRANKED BY TEST MACRO F1")

print(
    summary_df[
        [
            "model",
            "feature_set",
            "micro_f1",
            "macro_f1",
            "macro_average_precision",
            "training_time_seconds"
        ]
    ].to_string(index=False)
)


# ============================================================
# 12. FINAL EXECUTION SUMMARY
# ============================================================

total_time = time.time() - overall_start

print("\n" + "=" * 75)
print("ALL EXPERIMENTS FINISHED")
print("=" * 75)

print(
    f"Total execution time: "
    f"{total_time / 60:.2f} minutes"
)

print(f"\nSummary file: {summary_path}")

print(f"Results directory: {OUTPUT_DIR}")

print("\nCompleted experiments:")
print(len(all_results))

print("\nFeature extraction and model training pipeline finished.")

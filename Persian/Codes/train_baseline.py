
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    accuracy_score,
    average_precision_score,
    classification_report
)

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\MAFirstTerm\KalanDade")

FEATURE_DIR = ROOT / "features" / "classical"
LABEL_DIR = FEATURE_DIR / "labels"

OUTPUT_DIR = ROOT / "models" / "classical" / "baseline"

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

# Save trained models for later experiments
SAVE_MODELS = True

# Always retrain in this baseline version
# This avoids accidentally reusing old incomplete results.
RESUME_COMPLETED = False


# ============================================================
# 2. FIXED MODEL CONFIGURATIONS
# ============================================================

def build_models():

    models = {}

    # --------------------------------------------------------
    # Linear SVM
    # --------------------------------------------------------

    models["SVM"] = LinearSVC(
        C=0.05,
        class_weight="balanced",
        dual=True,
        loss="hinge",
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    models["RandomForest"] = RandomForestClassifier(
        n_estimators=600,
        min_samples_split=2,
        min_samples_leaf=4,
        max_features="sqrt",
        max_depth=40,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    models["XGBoost"] = XGBClassifier(
        subsample=1.0,
        reg_lambda=1,
        n_estimators=600,
        min_child_weight=3,
        max_depth=5,
        learning_rate=0.1,
        gamma=0.3,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0
    )

    return models


# ============================================================
# 3. LOAD LABELS
# ============================================================

print("=" * 70)
print("LOADING LABELS")
print("=" * 70)

Y_TRAIN = np.load(
    LABEL_DIR / "y_train.npy"
).astype(np.int8)

Y_VALIDATION = np.load(
    LABEL_DIR / "y_validation.npy"
).astype(np.int8)

Y_TEST = np.load(
    LABEL_DIR / "y_test.npy"
).astype(np.int8)


print("Train:", Y_TRAIN.shape)
print("Validation:", Y_VALIDATION.shape)
print("Test:", Y_TEST.shape)

print("\nLabel distribution:")

for i, label in enumerate(LABEL_COLUMNS):

    print(
        f"{label:12s} | "
        f"Train: {Y_TRAIN[:, i].sum():5d} | "
        f"Validation: {Y_VALIDATION[:, i].sum():5d} | "
        f"Test: {Y_TEST[:, i].sum():5d}"
    )


# ============================================================
# 4. VALIDATE LABEL SHAPES
# ============================================================

assert Y_TRAIN.shape[1] == len(LABEL_COLUMNS)
assert Y_VALIDATION.shape[1] == len(LABEL_COLUMNS)
assert Y_TEST.shape[1] == len(LABEL_COLUMNS)


# ============================================================
# 5. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred, scores):

    result = {}

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    result["micro_precision"] = float(
        precision_score(
            y_true,
            y_pred,
            average="micro",
            zero_division=0
        )
    )

    result["micro_recall"] = float(
        recall_score(
            y_true,
            y_pred,
            average="micro",
            zero_division=0
        )
    )

    result["micro_f1"] = float(
        f1_score(
            y_true,
            y_pred,
            average="micro",
            zero_division=0
        )
    )

    result["macro_precision"] = float(
        precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    result["macro_recall"] = float(
        recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    result["macro_f1"] = float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    result["weighted_f1"] = float(
        f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )

    result["samples_f1"] = float(
        f1_score(
            y_true,
            y_pred,
            average="samples",
            zero_division=0
        )
    )

    result["hamming_loss"] = float(
        hamming_loss(y_true, y_pred)
    )

    result["subset_accuracy"] = float(
        accuracy_score(y_true, y_pred)
    )

    # --------------------------------------------------------
    # Average Precision
    # --------------------------------------------------------

    result["micro_average_precision"] = float(
        average_precision_score(
            y_true,
            scores,
            average="micro"
        )
    )

    result["macro_average_precision"] = float(
        average_precision_score(
            y_true,
            scores,
            average="macro"
        )
    )

    # --------------------------------------------------------
    # Per-label metrics
    # --------------------------------------------------------

    per_label = {}

    for i, label in enumerate(LABEL_COLUMNS):

        per_label[label] = {

            "precision": float(
                precision_score(
                    y_true[:, i],
                    y_pred[:, i],
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_true[:, i],
                    y_pred[:, i],
                    zero_division=0
                )
            ),

            "f1": float(
                f1_score(
                    y_true[:, i],
                    y_pred[:, i],
                    zero_division=0
                )
            ),

            "average_precision": float(
                average_precision_score(
                    y_true[:, i],
                    scores[:, i]
                )
            ),

            "actual_positive": int(
                y_true[:, i].sum()
            ),

            "predicted_positive": int(
                y_pred[:, i].sum()
            )
        }

    result["per_label"] = per_label

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    result["classification_report"] = classification_report(
        y_true,
        y_pred,
        target_names=LABEL_COLUMNS,
        output_dict=True,
        zero_division=0
    )

    return result


# ============================================================
# 6. PREDICTION SCORE EXTRACTION
# ============================================================

def get_scores(model, X):

    # SVM produces decision scores, not probabilities.
    if hasattr(model, "decision_function"):

        scores = model.decision_function(X)

    else:

        scores = model.predict_proba(X)

    scores = np.asarray(scores)

    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)

    return scores.astype(np.float32)


# ============================================================
# 7. BASELINE THRESHOLDS
# ============================================================

def get_baseline_threshold(model_name):

    if model_name == "SVM":
        return np.zeros(len(LABEL_COLUMNS), dtype=np.float32)

    return np.full(
        len(LABEL_COLUMNS),
        0.5,
        dtype=np.float32
    )


def apply_thresholds(scores, thresholds):

    return (
        scores >= thresholds.reshape(1, -1)
    ).astype(np.int8)


# ============================================================
# 8. LOAD FEATURE MATRICES
# ============================================================

def load_features(feature_name):

    feature_path = FEATURE_DIR / feature_name

    X_train = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(
        feature_path / "X_train.npz"
    )

    X_validation = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(
        feature_path / "X_validation.npz"
    )

    X_test = __import__("scipy.sparse", fromlist=["load_npz"]).load_npz(
        feature_path / "X_test.npz"
    )

    return X_train, X_validation, X_test


# ============================================================
# 9. EXPERIMENT RUNNER
# ============================================================

def run_experiment(model_name, feature_name, base_estimator):

    experiment_name = f"{model_name}_{feature_name}"

    experiment_dir = OUTPUT_DIR / experiment_name

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 70)

    model_path = experiment_dir / "model.joblib"

    # --------------------------------------------------------
    # Load features
    # --------------------------------------------------------

    print("\nLoading feature matrices...")

    X_train, X_validation, X_test = load_features(
        feature_name
    )

    print("X_train:", X_train.shape)
    print("X_validation:", X_validation.shape)
    print("X_test:", X_test.shape)

    assert X_train.shape[0] == Y_TRAIN.shape[0]
    assert X_validation.shape[0] == Y_VALIDATION.shape[0]
    assert X_test.shape[0] == Y_TEST.shape[0]

    # --------------------------------------------------------
    # Build One-vs-Rest model
    # --------------------------------------------------------

    model = OneVsRestClassifier(
        estimator=base_estimator,
        n_jobs=1
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\nStarting training...")

    start_time = time.time()

    model.fit(
        X_train,
        Y_TRAIN
    )

    training_seconds = time.time() - start_time

    print(
        f"Training completed in "
        f"{training_seconds:.2f} seconds"
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    if SAVE_MODELS:

        print("\nSaving trained model...")

        joblib.dump(
            model,
            model_path,
            compress=3
        )

    # --------------------------------------------------------
    # Baseline thresholds
    # --------------------------------------------------------

    thresholds = get_baseline_threshold(
        model_name
    )

    # --------------------------------------------------------
    # Validation predictions
    # --------------------------------------------------------

    print("\nGenerating Validation predictions...")

    validation_scores = get_scores(
        model,
        X_validation
    )

    validation_predictions = apply_thresholds(
        validation_scores,
        thresholds
    )

    validation_metrics = calculate_metrics(
        Y_VALIDATION,
        validation_predictions,
        validation_scores
    )

    np.save(
        experiment_dir / "scores_validation.npy",
        validation_scores
    )

    np.save(
        experiment_dir / "predictions_validation.npy",
        validation_predictions
    )

    # --------------------------------------------------------
    # Test predictions
    # --------------------------------------------------------

    print("\nGenerating Test predictions...")

    test_scores = get_scores(
        model,
        X_test
    )

    test_predictions = apply_thresholds(
        test_scores,
        thresholds
    )

    test_metrics = calculate_metrics(
        Y_TEST,
        test_predictions,
        test_scores
    )

    np.save(
        experiment_dir / "scores_test.npy",
        test_scores
    )

    np.save(
        experiment_dir / "predictions_test.npy",
        test_predictions
    )

    # --------------------------------------------------------
    # Save thresholds
    # --------------------------------------------------------

    threshold_dict = {
        label: float(thresholds[i])
        for i, label in enumerate(LABEL_COLUMNS)
    }

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics = {

        "experiment": experiment_name,

        "model": model_name,

        "feature_set": feature_name,

        "training_seconds": float(training_seconds),

        "thresholds": threshold_dict,

        "validation": validation_metrics,

        "test": test_metrics
    }

    with open(
        experiment_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            ensure_ascii=False,
            indent=4
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\nVALIDATION RESULTS")

    print(
        f"Micro F1: "
        f"{validation_metrics['micro_f1']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{validation_metrics['macro_f1']:.4f}"
    )

    print(
        f"Macro AP: "
        f"{validation_metrics['macro_average_precision']:.4f}"
    )

    print("\nTEST RESULTS")

    print(
        f"Micro F1: "
        f"{test_metrics['micro_f1']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{test_metrics['macro_f1']:.4f}"
    )

    print(
        f"Macro AP: "
        f"{test_metrics['macro_average_precision']:.4f}"
    )

    print("\nPer-label Test Results:")

    for label, values in test_metrics["per_label"].items():

        print(
            f"{label:12s} | "
            f"P: {values['precision']:.4f} | "
            f"R: {values['recall']:.4f} | "
            f"F1: {values['f1']:.4f} | "
            f"AP: {values['average_precision']:.4f} | "
            f"Predicted: {values['predicted_positive']}"
        )

    # --------------------------------------------------------
    # Summary row
    # --------------------------------------------------------

    summary_row = {

        "Model": model_name,

        "Feature_Set": feature_name,

        "Training_Seconds": training_seconds,

        "Validation_Micro_Precision":
            validation_metrics["micro_precision"],

        "Validation_Micro_Recall":
            validation_metrics["micro_recall"],

        "Validation_Micro_F1":
            validation_metrics["micro_f1"],

        "Validation_Macro_Precision":
            validation_metrics["macro_precision"],

        "Validation_Macro_Recall":
            validation_metrics["macro_recall"],

        "Validation_Macro_F1":
            validation_metrics["macro_f1"],

        "Validation_Micro_AP":
            validation_metrics["micro_average_precision"],

        "Validation_Macro_AP":
            validation_metrics["macro_average_precision"],

        "Test_Micro_Precision":
            test_metrics["micro_precision"],

        "Test_Micro_Recall":
            test_metrics["micro_recall"],

        "Test_Micro_F1":
            test_metrics["micro_f1"],

        "Test_Macro_Precision":
            test_metrics["macro_precision"],

        "Test_Macro_Recall":
            test_metrics["macro_recall"],

        "Test_Macro_F1":
            test_metrics["macro_f1"],

        "Test_Weighted_F1":
            test_metrics["weighted_f1"],

        "Test_Hamming_Loss":
            test_metrics["hamming_loss"],

        "Test_Subset_Accuracy":
            test_metrics["subset_accuracy"],

        "Test_Micro_AP":
            test_metrics["micro_average_precision"],

        "Test_Macro_AP":
            test_metrics["macro_average_precision"]
    }

    return summary_row


# ============================================================
# 10. RUN ALL 15 EXPERIMENTS
# ============================================================

print("\n" + "#" * 70)
print("STARTING BASELINE EXPERIMENTS")
print("#" * 70)

all_models = build_models()

all_results = []

total_experiments = (
    len(all_models) * len(FEATURE_SETS)
)

experiment_counter = 0

for model_name, base_estimator in all_models.items():

    for feature_name in FEATURE_SETS:

        experiment_counter += 1

        print("\n")
        print(
            f"EXPERIMENT "
            f"{experiment_counter}/{total_experiments}"
        )

        result = run_experiment(
            model_name,
            feature_name,
            base_estimator
        )

        all_results.append(result)

        # Save intermediate summary after each experiment
        summary_df = pd.DataFrame(all_results)

        summary_df = summary_df.sort_values(
            by="Test_Macro_F1",
            ascending=False
        )

        summary_df.to_csv(
            OUTPUT_DIR / "baseline_summary.csv",
            index=False,
            encoding="utf-8-sig"
        )


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame(all_results)

summary_df = summary_df.sort_values(
    by="Test_Macro_F1",
    ascending=False
)

summary_df.to_csv(
    OUTPUT_DIR / "baseline_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("BASELINE EXPERIMENTS COMPLETED")
print("=" * 70)

print("\nRanking by Test Macro F1:\n")

print(
    summary_df[
        [
            "Model",
            "Feature_Set",
            "Validation_Macro_F1",
            "Test_Macro_F1",
            "Test_Micro_F1",
            "Test_Macro_AP",
            "Training_Seconds"
        ]
    ].to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_DIR)

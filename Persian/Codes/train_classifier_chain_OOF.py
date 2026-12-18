
import os
import json
import time
import inspect
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib

from sklearn.multioutput import ClassifierChain
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    hamming_loss,
    accuracy_score
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = r"D:\MAFirstTerm\KalanDade"

FEATURE_DIR = os.path.join(
    PROJECT_DIR, "features", "classical"
)

LABEL_DIR = os.path.join(
    PROJECT_DIR, "features", "classical", "labels"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "models",
    "classical",
    "classifier_chain_oof"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABELS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

RANDOM_STATE = 42
N_FOLDS = 5

# Keep the same feature selection as the previous Chain experiment.
MODEL_FEATURES = {
    "LinearSVM": "char",
    "RandomForest": "word_char_wb",
    "XGBoost": "word_char_wb"
}

# Thresholds are unchanged.
THRESHOLDS = {
    "LinearSVM": 0.0,
    "RandomForest": 0.5,
    "XGBoost": 0.5
}


# ============================================================
# 2. FIXED MODEL CONFIGURATIONS
# ============================================================

def create_base_model(model_name):

    if model_name == "LinearSVM":

        return LinearSVC(
            C=0.05,
            class_weight="balanced",
            dual=True,
            loss="hinge",
            random_state=42
        )

    elif model_name == "RandomForest":

        return RandomForestClassifier(
            n_estimators=600,
            min_samples_split=2,
            min_samples_leaf=4,
            max_features="sqrt",
            max_depth=40,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "XGBoost":

        return XGBClassifier(
            subsample=1.0,
            reg_lambda=1,
            n_estimators=600,
            min_child_weight=3,
            max_depth=5,
            learning_rate=0.1,
            gamma=0.3,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_labels():

    y_train = np.load(
        os.path.join(LABEL_DIR, "y_train.npy")
    )

    y_validation = np.load(
        os.path.join(LABEL_DIR, "y_validation.npy")
    )

    y_test = np.load(
        os.path.join(LABEL_DIR, "y_test.npy")
    )

    for split_name, y in [
        ("Train", y_train),
        ("Validation", y_validation),
        ("Test", y_test)
    ]:

        if y.ndim != 2 or y.shape[1] != len(LABELS):
            raise ValueError(
                f"Invalid {split_name} label shape: {y.shape}"
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                f"{split_name} contains non-binary labels."
            )

        print(
            f"{split_name} labels: {y.shape}"
        )

    return y_train, y_validation, y_test


def load_features(feature_name):

    feature_path = os.path.join(
        FEATURE_DIR, feature_name
    )

    X_train = sp.load_npz(
        os.path.join(feature_path, "X_train.npz")
    )

    X_validation = sp.load_npz(
        os.path.join(feature_path, "X_validation.npz")
    )

    X_test = sp.load_npz(
        os.path.join(feature_path, "X_test.npz")
    )

    print(f"\nFeature set: {feature_name}")
    print("Train:", X_train.shape)
    print("Validation:", X_validation.shape)
    print("Test:", X_test.shape)

    return X_train, X_validation, X_test


# ============================================================
# 4. CREATE OOF CLASSIFIER CHAIN
# ============================================================

def create_oof_chain(base_model):

    # Keep the original label order.
    label_order = np.arange(len(LABELS))

    parameters = inspect.signature(
        ClassifierChain
    ).parameters

    chain_kwargs = {
        "order": label_order,
        "cv": N_FOLDS,
        "random_state": RANDOM_STATE
    }

    # sklearn versions use either estimator or base_estimator.
    if "estimator" in parameters:
        chain_kwargs["estimator"] = base_model
    else:
        chain_kwargs["base_estimator"] = base_model

    if "chain_method" in parameters:
        chain_kwargs["chain_method"] = "predict"

    return ClassifierChain(**chain_kwargs)


# ============================================================
# 5. EXTRACT CHAIN SCORES
# ============================================================

def get_chain_scores(chain_model, X):

    n_samples = X.shape[0]
    n_labels = len(LABELS)

    predictions = np.zeros(
        (n_samples, n_labels),
        dtype=np.int32
    )

    scores = np.zeros(
        (n_samples, n_labels),
        dtype=np.float32
    )

    previous_predictions = []

    for chain_position, estimator in enumerate(
        chain_model.estimators_
    ):

        original_label_index = int(
            chain_model.order_[chain_position]
        )

        # Add predictions of previous labels to the feature matrix.
        if len(previous_predictions) == 0:

            X_augmented = X

        else:

            previous_matrix = np.column_stack(
                previous_predictions
            )

            X_augmented = sp.hstack(
                [
                    X,
                    sp.csr_matrix(previous_matrix)
                ],
                format="csr"
            )

        # Predictions must follow the actual chain inference process.
        current_prediction = estimator.predict(
            X_augmented
        ).astype(np.int32)

        # Obtain continuous scores for Average Precision.
        if hasattr(estimator, "decision_function"):

            current_score = estimator.decision_function(
                X_augmented
            )

        elif hasattr(estimator, "predict_proba"):

            probabilities = estimator.predict_proba(
                X_augmented
            )

            if probabilities.ndim == 1:
                current_score = probabilities

            else:
                classes = list(estimator.classes_)

                positive_index = classes.index(1)

                current_score = probabilities[
                    :, positive_index
                ]

        else:
            raise RuntimeError(
                "Estimator does not support decision_function "
                "or predict_proba."
            )

        predictions[
            :, original_label_index
        ] = current_prediction

        scores[
            :, original_label_index
        ] = np.asarray(
            current_score,
            dtype=np.float32
        )

        previous_predictions.append(
            current_prediction
        )

    return predictions, scores


# ============================================================
# 6. EVALUATION
# ============================================================

def calculate_metrics(y_true, y_pred, y_scores):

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

    metrics["hamming_loss"] = hamming_loss(
        y_true,
        y_pred
    )

    metrics["subset_accuracy"] = accuracy_score(
        y_true,
        y_pred
    )

    metrics["micro_ap"] = average_precision_score(
        y_true,
        y_scores,
        average="micro"
    )

    metrics["macro_ap"] = average_precision_score(
        y_true,
        y_scores,
        average="macro"
    )

    return metrics


# ============================================================
# 7. SAVE EXPERIMENT RESULTS
# ============================================================

def save_split_results(
    model_dir,
    split_name,
    y_true,
    predictions,
    scores
):

    np.save(
        os.path.join(
            model_dir,
            f"predictions_{split_name}.npy"
        ),
        predictions
    )

    np.save(
        os.path.join(
            model_dir,
            f"scores_{split_name}.npy"
        ),
        scores
    )

    metrics = calculate_metrics(
        y_true,
        predictions,
        scores
    )

    with open(
        os.path.join(
            model_dir,
            f"metrics_{split_name}.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics


# ============================================================
# 8. TRAIN ONE OOF CLASSIFIER CHAIN
# ============================================================

def train_model(
    model_name,
    feature_name,
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test
):

    print("\n" + "=" * 70)
    print(f"MODEL: {model_name}")
    print(f"FEATURES: {feature_name}")
    print(f"OOF FOLDS: {N_FOLDS}")
    print("=" * 70)

    model_dir = os.path.join(
        OUTPUT_DIR,
        model_name
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    base_model = create_base_model(
        model_name
    )

    chain_model = create_oof_chain(
        base_model
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nTraining OOF Classifier Chain...")

    start_time = time.time()

    chain_model.fit(
        X_train,
        y_train
    )

    training_seconds = time.time() - start_time

    print(
        f"Training completed in "
        f"{training_seconds:.2f} seconds"
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        chain_model,
        os.path.join(
            model_dir,
            "model.joblib"
        )
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nEvaluating Validation...")

    val_predictions, val_scores = get_chain_scores(
        chain_model,
        X_validation
    )

    val_metrics = save_split_results(
        model_dir,
        "validation",
        y_validation,
        val_predictions,
        val_scores
    )

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    print("\nEvaluating Test...")

    test_predictions, test_scores = get_chain_scores(
        chain_model,
        X_test
    )

    test_metrics = save_split_results(
        model_dir,
        "test",
        y_test,
        test_predictions,
        test_scores
    )

    # --------------------------------------------------------
    # EXPERIMENT INFORMATION
    # --------------------------------------------------------

    experiment_info = {
        "model": model_name,
        "feature_set": feature_name,
        "method": "ClassifierChain",
        "training_strategy": "Out-of-Fold",
        "cv_folds": N_FOLDS,
        "chain_method": "predict",
        "label_order": LABELS,
        "threshold": THRESHOLDS[model_name],
        "training_seconds": training_seconds
    }

    with open(
        os.path.join(
            model_dir,
            "experiment_info.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            experiment_info,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\nVALIDATION METRICS")

    for key, value in val_metrics.items():
        print(f"{key}: {value:.6f}")

    print("\nTEST METRICS")

    for key, value in test_metrics.items():
        print(f"{key}: {value:.6f}")

    print("\nModel saved:", model_dir)

    return {
        "model": model_name,
        "feature_set": feature_name,
        "training_seconds": training_seconds,

        **{
            f"validation_{key}": value
            for key, value in val_metrics.items()
        },

        **{
            f"test_{key}": value
            for key, value in test_metrics.items()
        }
    }


# ============================================================
# 9. LOAD LABELS
# ============================================================

print("\n" + "=" * 70)
print("LOADING LABELS")
print("=" * 70)

y_train, y_validation, y_test = load_labels()


# ============================================================
# 10. RUN ALL THREE MODELS
# ============================================================

all_results = []

for model_name, feature_name in MODEL_FEATURES.items():

    X_train, X_validation, X_test = load_features(
        feature_name
    )

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"{model_name}: Train feature/label mismatch."
        )

    if X_validation.shape[0] != y_validation.shape[0]:
        raise ValueError(
            f"{model_name}: Validation feature/label mismatch."
        )

    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            f"{model_name}: Test feature/label mismatch."
        )

    result = train_model(
        model_name,
        feature_name,
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )

    all_results.append(result)

    del X_train
    del X_validation
    del X_test


# ============================================================
# 11. SAVE FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    all_results
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "classifier_chain_oof_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 70)
print("OOF CLASSIFIER CHAIN EXPERIMENT COMPLETED")
print("=" * 70)

print("\nFINAL SUMMARY:")
print(
    summary_df[
        [
            "model",
            "feature_set",
            "training_seconds",
            "validation_micro_f1",
            "validation_macro_f1",
            "validation_macro_ap",
            "test_micro_f1",
            "test_macro_f1",
            "test_macro_ap"
        ]
    ].to_string(index=False)
)

print("\nSummary saved to:")
print(summary_path)


import os
import json
import random
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    hamming_loss,
    accuracy_score,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"D:\MAFirstTerm\KalanDade")

SPLIT_DIR = PROJECT_DIR / "datasets" / "processed_mini" / "splits"

TRAIN_PATH = SPLIT_DIR / "train.csv"
VAL_PATH = SPLIT_DIR / "validation.csv"
TEST_PATH = SPLIT_DIR / "test.csv"

OUTPUT_DIR = PROJECT_DIR / "reports" / "minilm" / "few_shot_extended" / "final_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = OUTPUT_DIR / "embedding_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TEXT_COL = "text_minilm"

LABELS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

K = 500

SEEDS = [42, 43, 44, 45, 46]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 64

MAX_ITER = 2000
C_VALUE = 1.0

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

for name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    required_columns = [TEXT_COL] + LABELS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    print(f"{name}: {df.shape}")

X_train_text = train_df[TEXT_COL].fillna("").astype(str).tolist()
X_val_text = val_df[TEXT_COL].fillna("").astype(str).tolist()
X_test_text = test_df[TEXT_COL].fillna("").astype(str).tolist()

y_train = train_df[LABELS].astype(int).values
y_val = val_df[LABELS].astype(int).values
y_test = test_df[LABELS].astype(int).values

# ============================================================
# EMBEDDING CACHE
# ============================================================

def get_text_hash(texts):
    joined = "\n".join(texts)

    return hashlib.md5(
        joined.encode("utf-8")
    ).hexdigest()


def load_or_create_embeddings(
    model,
    texts,
    split_name
):
    cache_path = CACHE_DIR / f"{split_name}_embeddings.npz"

    text_hash = get_text_hash(texts)

    if cache_path.exists():

        print(f"\nLoading cached {split_name} embeddings...")

        cached = np.load(cache_path)

        cached_hash = str(cached["text_hash"].item())

        if cached_hash == text_hash:

            embeddings = cached["embeddings"]

            if len(embeddings) == len(texts):
                print(
                    f"Cache valid: {embeddings.shape}"
                )
                return embeddings

        print("Cache mismatch. Recomputing embeddings...")

    print(f"\nEncoding {split_name}...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device=DEVICE
    )

    embeddings = embeddings.astype(np.float32)

    np.savez_compressed(
        cache_path,
        embeddings=embeddings,
        text_hash=text_hash
    )

    print(
        f"Saved {split_name} embeddings: {embeddings.shape}"
    )

    return embeddings


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING MINILM")
print("=" * 70)

print("Device:", DEVICE)

if DEVICE == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE
)

model.eval()

# ============================================================
# GENERATE / LOAD EMBEDDINGS
# ============================================================

X_train = load_or_create_embeddings(
    model,
    X_train_text,
    "train"
)

X_val = load_or_create_embeddings(
    model,
    X_val_text,
    "validation"
)

X_test = load_or_create_embeddings(
    model,
    X_test_text,
    "test"
)

del model

if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\nEmbedding shapes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# ============================================================
# PREVALENCE-MATCHED SAMPLING
# ============================================================

def sample_prevalence_matched(
    X,
    y,
    k,
    rng
):
    positive_indices = np.where(y == 1)[0]
    negative_indices = np.where(y == 0)[0]

    n_positive = len(positive_indices)
    n_negative = len(negative_indices)

    if n_positive < k:
        raise ValueError(
            f"Only {n_positive} positives available; K={k}"
        )

    # Preserve the original positive/negative ratio.
    negative_budget = round(
        k * n_negative / n_positive
    )

    negative_budget = min(
        negative_budget,
        n_negative
    )

    selected_positive = rng.choice(
        positive_indices,
        size=k,
        replace=False
    )

    selected_negative = rng.choice(
        negative_indices,
        size=negative_budget,
        replace=False
    )

    selected_indices = np.concatenate([
        selected_positive,
        selected_negative
    ])

    # Shuffle selected examples.
    rng.shuffle(selected_indices)

    return (
        X[selected_indices],
        y[selected_indices],
        k,
        negative_budget
    )


# ============================================================
# THRESHOLD OPTIMIZATION ON VALIDATION
# ============================================================

def find_best_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    denominator = precision[:-1] + recall[:-1]

    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = np.argmax(f1_values)

    return float(thresholds[best_index])


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    thresholds
):

    predictions = (
        probabilities >= thresholds.reshape(1, -1)
    ).astype(int)

    metrics = {
        "micro_precision": precision_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        ),

        "micro_recall": recall_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        ),

        "micro_f1": f1_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        ),

        "macro_precision": precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "hamming_loss": hamming_loss(
            y_true,
            predictions
        ),

        "subset_accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "micro_ap": average_precision_score(
            y_true,
            probabilities,
            average="micro"
        ),

        "macro_ap": average_precision_score(
            y_true,
            probabilities,
            average="macro"
        )
    }

    return metrics, predictions


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

all_seed_metrics = []
all_label_metrics = []
all_thresholds = []

all_test_predictions = []

print("\n" + "=" * 70)
print("FINAL FEW-SHOT TEST")
print("=" * 70)

print("Classifier: Logistic Regression")
print("Sampling: Prevalence-matched")
print("K:", K)
print("Seeds:", SEEDS)

for seed in SEEDS:

    print("\n" + "#" * 70)
    print(f"SEED: {seed}")
    print("#" * 70)

    set_seed(seed)

    # Same random generator is used sequentially
    # across labels for this seed.
    rng = np.random.RandomState(seed)

    val_probabilities = np.zeros(
        (len(y_val), len(LABELS)),
        dtype=np.float32
    )

    test_probabilities = np.zeros(
        (len(y_test), len(LABELS)),
        dtype=np.float32
    )

    thresholds = np.zeros(
        len(LABELS),
        dtype=np.float32
    )

    seed_sampling_info = []

    # --------------------------------------------------------
    # Independent binary classifier for each emotion
    # --------------------------------------------------------

    for label_idx, label in enumerate(LABELS):

        print(f"\nTraining label: {label}")

        y_label_train = y_train[:, label_idx]
        y_label_val = y_val[:, label_idx]

        X_sampled, y_sampled, n_pos, n_neg = (
            sample_prevalence_matched(
                X_train,
                y_label_train,
                K,
                rng
            )
        )

        print(
            f"Selected positives: {n_pos} | "
            f"Selected negatives: {n_neg}"
        )

        classifier = LogisticRegression(
            C=C_VALUE,
            max_iter=MAX_ITER,
            solver="liblinear",
            random_state=seed
        )

        classifier.fit(
            X_sampled,
            y_sampled
        )

        # Validation probabilities
        val_prob = classifier.predict_proba(
            X_val
        )[:, 1]

        val_probabilities[:, label_idx] = val_prob

        # Threshold selected ONLY on Validation
        threshold = find_best_threshold(
            y_label_val,
            val_prob
        )

        thresholds[label_idx] = threshold

        # Test probabilities
        test_prob = classifier.predict_proba(
            X_test
        )[:, 1]

        test_probabilities[:, label_idx] = test_prob

        seed_sampling_info.append({
            "seed": seed,
            "label": label,
            "positive_samples": int(n_pos),
            "negative_samples": int(n_neg),
            "threshold": float(threshold)
        })

        print(
            f"Validation threshold: {threshold:.6f}"
        )

    # --------------------------------------------------------
    # VALIDATION METRICS
    # --------------------------------------------------------

    val_metrics, val_predictions = calculate_metrics(
        y_val,
        val_probabilities,
        thresholds
    )

    # --------------------------------------------------------
    # FINAL TEST METRICS
    # --------------------------------------------------------

    test_metrics, test_predictions = calculate_metrics(
        y_test,
        test_probabilities,
        thresholds
    )

    print("\nValidation Macro-F1:", round(
        val_metrics["macro_f1"], 4
    ))

    print("Test Macro-F1:", round(
        test_metrics["macro_f1"], 4
    ))

    print("Test Micro-F1:", round(
        test_metrics["micro_f1"], 4
    ))

    # --------------------------------------------------------
    # SAVE SEED METRICS
    # --------------------------------------------------------

    seed_result = {
        "seed": seed,
        "classifier": "logistic_regression",
        "shot_budget": K,
        "sampling_regime": "prevalence_matched"
    }

    for metric_name, value in val_metrics.items():
        seed_result[f"validation_{metric_name}"] = value

    for metric_name, value in test_metrics.items():
        seed_result[f"test_{metric_name}"] = value

    all_seed_metrics.append(seed_result)

    # --------------------------------------------------------
    # SAVE THRESHOLDS
    # --------------------------------------------------------

    for label_idx, label in enumerate(LABELS):

        all_thresholds.append({
            "seed": seed,
            "label": label,
            "threshold": float(thresholds[label_idx])
        })

    # --------------------------------------------------------
    # PER-LABEL TEST METRICS
    # --------------------------------------------------------

    for label_idx, label in enumerate(LABELS):

        y_true_label = y_test[:, label_idx]
        y_pred_label = test_predictions[:, label_idx]
        y_prob_label = test_probabilities[:, label_idx]

        all_label_metrics.append({
            "seed": seed,
            "label": label,

            "precision": precision_score(
                y_true_label,
                y_pred_label,
                zero_division=0
            ),

            "recall": recall_score(
                y_true_label,
                y_pred_label,
                zero_division=0
            ),

            "f1": f1_score(
                y_true_label,
                y_pred_label,
                zero_division=0
            ),

            "average_precision": average_precision_score(
                y_true_label,
                y_prob_label
            ),

            "threshold": float(thresholds[label_idx])
        })

    # --------------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
    "seed": np.full(len(y_test), seed)
    })

    for label_idx, label in enumerate(LABELS):

        prediction_df[f"{label}_true"] = y_test[:, label_idx]

        prediction_df[f"{label}_probability"] = (
            test_probabilities[:, label_idx]
        )

        prediction_df[f"{label}_prediction"] = (
            test_predictions[:, label_idx]
        )

    prediction_df.to_csv(
        OUTPUT_DIR / f"test_predictions_seed_{seed}.csv",
        index=False
    )

    all_test_predictions.append(prediction_df)

    # Save sampling information and thresholds
    with open(
        OUTPUT_DIR / f"seed_{seed}_details.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "seed": seed,
                "sampling": seed_sampling_info,
                "thresholds": {
                    label: float(thresholds[i])
                    for i, label in enumerate(LABELS)
                },
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics
            },
            f,
            ensure_ascii=False,
            indent=4
        )


# ============================================================
# AGGREGATE RESULTS
# ============================================================

seed_metrics_df = pd.DataFrame(all_seed_metrics)

seed_metrics_df.to_csv(
    OUTPUT_DIR / "test_metrics_per_seed.csv",
    index=False
)

thresholds_df = pd.DataFrame(all_thresholds)

thresholds_df.to_csv(
    OUTPUT_DIR / "validation_thresholds_per_seed.csv",
    index=False
)

label_metrics_df = pd.DataFrame(all_label_metrics)

label_metrics_df.to_csv(
    OUTPUT_DIR / "test_per_label_metrics.csv",
    index=False
)

# ============================================================
# MEAN AND STANDARD DEVIATION
# ============================================================

metric_names = [
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "hamming_loss",
    "subset_accuracy",
    "micro_ap",
    "macro_ap"
]

summary_rows = []

for metric in metric_names:

    values = seed_metrics_df[
        f"test_{metric}"
    ].values

    summary_rows.append({
        "metric": metric,
        "mean": np.mean(values),
        "std": np.std(values, ddof=1)
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "test_metrics_summary.csv",
    index=False
)

# ============================================================
# PER-LABEL AGGREGATED RESULTS
# ============================================================

label_summary = (
    label_metrics_df
    .groupby("label")
    .agg({
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "f1": ["mean", "std"],
        "average_precision": ["mean", "std"],
        "threshold": ["mean", "std"]
    })
)

label_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in label_summary.columns
]

label_summary = label_summary.reset_index()

label_summary.to_csv(
    OUTPUT_DIR / "test_per_label_summary.csv",
    index=False
)

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print("\nOverall Metrics:")
print(summary_df.to_string(index=False))

print("\nPer-label Metrics:")
print(label_summary.to_string(index=False))

print("\n" + "=" * 70)
print("EXPERIMENT COMPLETED")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)


import os
import json
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    hamming_loss,
    accuracy_score,
    precision_recall_curve
)
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"D:\MAFirstTerm\KalanDade")

SPLIT_DIR = PROJECT_DIR / "datasets" / "processed_mini" / "splits"

OUTPUT_DIR = PROJECT_DIR / "reports" / "minilm" / "few_shot_extended"
CACHE_DIR = OUTPUT_DIR / "embedding_cache"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TEXT_COLUMN = "text_minilm"

LABELS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

SHOT_BUDGETS = [5, 10, 20, 50, 100, 200, 500]

# Five independent sampling runs
RANDOM_SEEDS = [42, 43, 44, 45, 46]

SAMPLING_REGIMES = [
    "balanced",
    "prevalence_matched"
]

KNN_NEIGHBORS = [1, 3, 5]

CLASSIFIERS = [
    "logistic_regression",
    "knn_1",
    "knn_3",
    "knn_5",
    "prototype"
]

BATCH_SIZE = 64
EMBEDDING_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Logistic Regression configuration
LR_C = 1.0
LR_MAX_ITER = 2000

# KNN configuration
KNN_WEIGHTS = "distance"
KNN_METRIC = "cosine"

# Threshold search
DEFAULT_THRESHOLD = 0.5

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# DATA LOADING
# ============================================================

print("=" * 70)
print("LOADING DATA SPLITS")
print("=" * 70)

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

for split_name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    required_columns = [TEXT_COLUMN] + LABELS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{split_name} is missing columns: {missing}"
        )

    df[TEXT_COLUMN] = (
        df[TEXT_COLUMN]
        .fillna("")
        .astype(str)
    )

    for label in LABELS:
        df[label] = pd.to_numeric(
            df[label],
            errors="coerce"
        ).fillna(0).astype(int)

    print(
        f"{split_name}: {df.shape} | "
        f"Empty texts: {(df[TEXT_COLUMN].str.strip() == '').sum()}"
    )

if (train_df[TEXT_COLUMN].str.strip() == "").any():
    raise ValueError("Train contains empty text rows.")

if (val_df[TEXT_COLUMN].str.strip() == "").any():
    raise ValueError("Validation contains empty text rows.")

if (test_df[TEXT_COLUMN].str.strip() == "").any():
    raise ValueError("Test contains empty text rows.")


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("TRAIN LABEL DISTRIBUTION")
print("=" * 70)

for label in LABELS:
    positives = int(train_df[label].sum())
    negatives = len(train_df) - positives
    prevalence = positives / len(train_df)

    print(
        f"{label:12s} | "
        f"Positive: {positives:6d} | "
        f"Negative: {negatives:6d} | "
        f"Prevalence: {prevalence:.4f}"
    )


# ============================================================
# EMBEDDING CACHE
# ============================================================

def get_text_hash(texts):
    joined = "\n".join(texts)

    return hashlib.sha256(
        joined.encode("utf-8")
    ).hexdigest()


def load_or_create_embeddings(
    model,
    df,
    split_name
):
    texts = df[TEXT_COLUMN].tolist()

    text_hash = get_text_hash(texts)

    cache_file = CACHE_DIR / f"{split_name}.npy"
    metadata_file = CACHE_DIR / f"{split_name}_metadata.json"

    if cache_file.exists() and metadata_file.exists():

        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        cache_valid = (
            metadata.get("model_name") == MODEL_NAME
            and metadata.get("text_hash") == text_hash
            and metadata.get("row_count") == len(texts)
        )

        if cache_valid:
            print(f"Loading cached {split_name} embeddings...")

            embeddings = np.load(cache_file)

            if len(embeddings) == len(df):
                return embeddings.astype(np.float32)

    print(f"Generating {split_name} embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device=EMBEDDING_DEVICE
    )

    embeddings = embeddings.astype(np.float32)

    np.save(cache_file, embeddings)

    metadata = {
        "model_name": MODEL_NAME,
        "text_hash": text_hash,
        "row_count": len(texts),
        "embedding_dimension": int(embeddings.shape[1])
    }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=4
        )

    return embeddings


# ============================================================
# GENERATE / LOAD EMBEDDINGS
# ============================================================

print("\n" + "=" * 70)
print("LOADING SENTENCE TRANSFORMER")
print("=" * 70)

print(f"Device: {EMBEDDING_DEVICE}")
print(f"Model: {MODEL_NAME}")

embedding_model = SentenceTransformer(
    MODEL_NAME,
    device=EMBEDDING_DEVICE
)

X_train = load_or_create_embeddings(
    embedding_model,
    train_df,
    "train"
)

X_val = load_or_create_embeddings(
    embedding_model,
    val_df,
    "validation"
)

X_test = load_or_create_embeddings(
    embedding_model,
    test_df,
    "test"
)

del embedding_model

print("\nEmbedding shapes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ============================================================
# TARGET MATRICES
# ============================================================

Y_train = train_df[LABELS].to_numpy(dtype=np.int32)
Y_val = val_df[LABELS].to_numpy(dtype=np.int32)
Y_test = test_df[LABELS].to_numpy(dtype=np.int32)


# ============================================================
# FEW-SHOT SAMPLING
# ============================================================

def sample_few_shot_indices(
    y_train,
    shot_budget,
    regime,
    seed
):
    """
    Sampling is performed independently for each label.

    balanced:
        K positive + K negative samples per label.

    prevalence_matched:
        K positive samples + negative samples
        proportional to the original Train prevalence.

    The same sampled indices are used by all classifiers.
    """

    rng = np.random.default_rng(seed)

    sampled_indices = {}

    for label_idx, label in enumerate(LABELS):

        positive_indices = np.where(
            y_train[:, label_idx] == 1
        )[0]

        negative_indices = np.where(
            y_train[:, label_idx] == 0
        )[0]

        if len(positive_indices) < shot_budget:
            raise ValueError(
                f"Not enough positive samples for {label}. "
                f"Available={len(positive_indices)}, "
                f"Required={shot_budget}"
            )

        selected_positive = rng.choice(
            positive_indices,
            size=shot_budget,
            replace=False
        )

        if regime == "balanced":

            negative_budget = shot_budget

        elif regime == "prevalence_matched":

            positive_count = len(positive_indices)
            negative_count = len(negative_indices)

            negative_budget = int(
                round(
                    shot_budget *
                    negative_count /
                    positive_count
                )
            )

            negative_budget = max(
                negative_budget,
                shot_budget
            )

            negative_budget = min(
                negative_budget,
                len(negative_indices)
            )

        else:
            raise ValueError(
                f"Unknown sampling regime: {regime}"
            )

        selected_negative = rng.choice(
            negative_indices,
            size=negative_budget,
            replace=False
        )

        selected = np.concatenate([
            selected_positive,
            selected_negative
        ])

        rng.shuffle(selected)

        sampled_indices[label] = selected

    return sampled_indices


# ============================================================
# CLASSIFIER FACTORY
# ============================================================

def create_classifier(classifier_name):

    if classifier_name == "logistic_regression":

        return LogisticRegression(
            C=LR_C,
            max_iter=LR_MAX_ITER,
            solver="liblinear",
            random_state=42
        )

    if classifier_name.startswith("knn_"):

        n_neighbors = int(
            classifier_name.split("_")[1]
        )

        return KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=KNN_WEIGHTS,
            metric=KNN_METRIC,
            n_jobs=-1
        )

    raise ValueError(
        f"Unknown classifier: {classifier_name}"
    )


# ============================================================
# MODEL TRAINING AND SCORING
# ============================================================

def fit_and_predict_scores(
    classifier_name,
    sampled_indices,
    X_train,
    Y_train,
    X_eval
):
    """
    Trains one independent binary classifier per label.
    Returns continuous scores for all five labels.
    """

    scores = np.zeros(
        (len(X_eval), len(LABELS)),
        dtype=np.float32
    )

    for label_idx, label in enumerate(LABELS):

        indices = sampled_indices[label]

        X_sample = X_train[indices]
        y_sample = Y_train[indices, label_idx]

        if len(np.unique(y_sample)) != 2:
            raise ValueError(
                f"Both classes are required for {label}"
            )

        if classifier_name == "prototype":

            positive_embeddings = X_sample[
                y_sample == 1
            ]

            negative_embeddings = X_sample[
                y_sample == 0
            ]

            positive_centroid = np.mean(
                positive_embeddings,
                axis=0,
                keepdims=True
            )

            negative_centroid = np.mean(
                negative_embeddings,
                axis=0,
                keepdims=True
            )

            positive_similarity = cosine_similarity(
                X_eval,
                positive_centroid
            ).ravel()

            negative_similarity = cosine_similarity(
                X_eval,
                negative_centroid
            ).ravel()

            label_scores = (
                positive_similarity -
                negative_similarity
            )

        else:

            classifier = create_classifier(
                classifier_name
            )

            classifier.fit(
                X_sample,
                y_sample
            )

            positive_class_position = list(
                classifier.classes_
            ).index(1)

            label_scores = classifier.predict_proba(
                X_eval
            )[:, positive_class_position]

        scores[:, label_idx] = label_scores

    return scores


# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================

def find_best_thresholds(
    y_true,
    scores
):
    thresholds = []

    for label_idx in range(len(LABELS)):

        y_label = y_true[:, label_idx]
        score_label = scores[:, label_idx]

        precision, recall, threshold_values = (
            precision_recall_curve(
                y_label,
                score_label
            )
        )

        if len(threshold_values) == 0:
            thresholds.append(DEFAULT_THRESHOLD)
            continue

        precision = precision[:-1]
        recall = recall[:-1]

        f1_values = (
            2 * precision * recall /
            (precision + recall + 1e-12)
        )

        best_idx = int(np.nanargmax(f1_values))

        best_threshold = float(
            threshold_values[best_idx]
        )

        thresholds.append(best_threshold)

    return np.array(
        thresholds,
        dtype=np.float32
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    scores,
    thresholds
):
    predictions = (
        scores >= thresholds.reshape(1, -1)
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
            scores,
            average="micro"
        ),

        "macro_ap": average_precision_score(
            y_true,
            scores,
            average="macro"
        )
    }

    return metrics, predictions


# ============================================================
# PER-LABEL METRICS
# ============================================================

def calculate_per_label_metrics(
    y_true,
    predictions,
    scores
):
    rows = []

    for label_idx, label in enumerate(LABELS):

        y_label = y_true[:, label_idx]
        pred_label = predictions[:, label_idx]
        score_label = scores[:, label_idx]

        rows.append({
            "label": label,

            "precision": precision_score(
                y_label,
                pred_label,
                zero_division=0
            ),

            "recall": recall_score(
                y_label,
                pred_label,
                zero_division=0
            ),

            "f1": f1_score(
                y_label,
                pred_label,
                zero_division=0
            ),

            "average_precision": average_precision_score(
                y_label,
                score_label
            ),

            "support": int(y_label.sum())
        })

    return pd.DataFrame(rows)


# ============================================================
# EXPERIMENT RUNNER
# ============================================================

validation_results = []

total_experiments = (
    len(SHOT_BUDGETS)
    * len(SAMPLING_REGIMES)
    * len(RANDOM_SEEDS)
    * len(CLASSIFIERS)
)

experiment_counter = 0

print("\n" + "=" * 70)
print("STARTING FEW-SHOT EXPERIMENTS")
print("=" * 70)

print(f"Total experiments: {total_experiments}")


for shot_budget in SHOT_BUDGETS:

    for regime in SAMPLING_REGIMES:

        for seed in RANDOM_SEEDS:

            print("\n" + "-" * 70)
            print(
                f"Budget={shot_budget} | "
                f"Regime={regime} | "
                f"Seed={seed}"
            )
            print("-" * 70)

            sampled_indices = sample_few_shot_indices(
                Y_train,
                shot_budget,
                regime,
                seed
            )

            # Save the sample sizes for reproducibility
            sample_sizes = {
                label: int(len(indices))
                for label, indices in sampled_indices.items()
            }

            for classifier_name in CLASSIFIERS:

                experiment_counter += 1

                print(
                    f"[{experiment_counter}/{total_experiments}] "
                    f"{classifier_name}"
                )

                val_scores = fit_and_predict_scores(
                    classifier_name,
                    sampled_indices,
                    X_train,
                    Y_train,
                    X_val
                )

                val_thresholds = find_best_thresholds(
                    Y_val,
                    val_scores
                )

                val_metrics, val_predictions = calculate_metrics(
                    Y_val,
                    val_scores,
                    val_thresholds
                )

                result = {
                    "classifier": classifier_name,
                    "shot_budget": shot_budget,
                    "sampling_regime": regime,
                    "seed": seed,
                    "sample_sizes": json.dumps(sample_sizes),
                    "thresholds": json.dumps(
                        val_thresholds.tolist()
                    )
                }

                result.update(val_metrics)

                validation_results.append(result)

                # Save progress after each experiment
                pd.DataFrame(
                    validation_results
                ).to_csv(
                    OUTPUT_DIR / "validation_results_progress.csv",
                    index=False,
                    encoding="utf-8-sig"
                )


# ============================================================
# VALIDATION RESULTS
# ============================================================

validation_df = pd.DataFrame(
    validation_results
)

validation_df.to_csv(
    OUTPUT_DIR / "validation_results_all.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# AGGREGATE RESULTS ACROSS FIVE SEEDS
# ============================================================

group_columns = [
    "classifier",
    "shot_budget",
    "sampling_regime"
]

metric_columns = [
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

aggregated_results = (
    validation_df
    .groupby(group_columns)[metric_columns]
    .agg(["mean", "std"])
)

aggregated_results.columns = [
    f"{metric}_{stat}"
    for metric, stat in aggregated_results.columns
]

aggregated_results = (
    aggregated_results
    .reset_index()
)

aggregated_results = aggregated_results.sort_values(
    "macro_f1_mean",
    ascending=False
)

aggregated_results.to_csv(
    OUTPUT_DIR / "validation_aggregated_results.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SELECT BEST CONFIGURATION USING VALIDATION ONLY
# ============================================================

best_row = aggregated_results.iloc[0]

best_config = {
    "classifier": best_row["classifier"],
    "shot_budget": int(best_row["shot_budget"]),
    "sampling_regime": best_row["sampling_regime"],
    "selection_metric": "validation_macro_f1_mean",
    "validation_macro_f1_mean": float(
        best_row["macro_f1_mean"]
    ),
    "validation_macro_f1_std": float(
        best_row["macro_f1_std"]
    )
}

with open(
    OUTPUT_DIR / "best_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        best_config,
        f,
        ensure_ascii=False,
        indent=4
    )


print("\n" + "=" * 70)
print("BEST CONFIGURATION")
print("=" * 70)

print(json.dumps(
    best_config,
    ensure_ascii=False,
    indent=4
))


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

print(
    "The best configuration was selected using Validation only."
)

test_results = []
per_label_test_results = []
test_prediction_frames = []

for seed in RANDOM_SEEDS:

    print(f"\nFinal evaluation | Seed={seed}")

    sampled_indices = sample_few_shot_indices(
        Y_train,
        best_config["shot_budget"],
        best_config["sampling_regime"],
        seed
    )

    # Recreate validation scores to obtain thresholds
    val_scores = fit_and_predict_scores(
        best_config["classifier"],
        sampled_indices,
        X_train,
        Y_train,
        X_val
    )

    val_thresholds = find_best_thresholds(
        Y_val,
        val_scores
    )

    # Evaluate the same trained configuration on Test
    test_scores = fit_and_predict_scores(
        best_config["classifier"],
        sampled_indices,
        X_train,
        Y_train,
        X_test
    )

    test_metrics, test_predictions = calculate_metrics(
        Y_test,
        test_scores,
        val_thresholds
    )

    test_result = {
        "classifier": best_config["classifier"],
        "shot_budget": best_config["shot_budget"],
        "sampling_regime": best_config["sampling_regime"],
        "seed": seed,
        "thresholds": json.dumps(
            val_thresholds.tolist()
        )
    }

    test_result.update(test_metrics)

    test_results.append(test_result)

    label_metrics_df = calculate_per_label_metrics(
        Y_test,
        test_predictions,
        test_scores
    )

    label_metrics_df["seed"] = seed

    per_label_test_results.append(
        label_metrics_df
    )

    prediction_df = pd.DataFrame(
        test_predictions,
        columns=[
            f"{label}_prediction"
            for label in LABELS
        ]
    )

    prediction_df.insert(
        0,
        "row_index",
        test_df.index.to_numpy()
    )

    prediction_df["seed"] = seed

    test_prediction_frames.append(
        prediction_df
    )


# ============================================================
# SAVE FINAL TEST RESULTS
# ============================================================

test_results_df = pd.DataFrame(
    test_results
)

test_results_df.to_csv(
    OUTPUT_DIR / "final_test_results_by_seed.csv",
    index=False,
    encoding="utf-8-sig"
)

test_summary = (
    test_results_df[metric_columns]
    .agg(["mean", "std"])
    .T
    .reset_index()
)

test_summary.columns = [
    "metric",
    "mean",
    "std"
]

test_summary.to_csv(
    OUTPUT_DIR / "final_test_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


per_label_test_df = pd.concat(
    per_label_test_results,
    ignore_index=True
)

per_label_test_df.to_csv(
    OUTPUT_DIR / "final_test_per_label_by_seed.csv",
    index=False,
    encoding="utf-8-sig"
)

per_label_test_summary = (
    per_label_test_df
    .groupby("label")[
        [
            "precision",
            "recall",
            "f1",
            "average_precision"
        ]
    ]
    .agg(["mean", "std"])
)

per_label_test_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in per_label_test_summary.columns
]

per_label_test_summary = (
    per_label_test_summary
    .reset_index()
)

per_label_test_summary.to_csv(
    OUTPUT_DIR / "final_test_per_label_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

all_predictions_df = pd.concat(
    test_prediction_frames,
    ignore_index=True
)

all_predictions_df.to_csv(
    OUTPUT_DIR / "final_test_predictions_by_seed.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("FEW-SHOT EXPERIMENT COMPLETED")
print("=" * 70)

print("\nBest configuration:")
print(best_config)

print("\nFinal Test Results (mean across five seeds):")
print(
    test_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nPer-label Test Results:")
print(
    per_label_test_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(file.name)

print("\nAll experiments completed successfully.")

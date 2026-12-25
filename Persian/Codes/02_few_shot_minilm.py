
# ============================================================
# 02_few_shot_minilm.py
# Frozen Multilingual MiniLM + Few-shot Classification
# ============================================================

from pathlib import Path
import json
import hashlib
import warnings

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    hamming_loss,
    accuracy_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed_mini"
    / "splits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "minilm"
    / "few_shot"
)

EMBEDDING_DIR = OUTPUT_DIR / "embeddings"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TEXT_COLUMN = "text_minilm"

LABEL_COLUMNS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust",
]

RANDOM_STATE = 42

SHOT_BUDGETS = [5, 10, 20, 50]

BATCH_SIZE = 32

# Number of neighbors for KNN.
KNN_NEIGHBORS = 3

# Logistic Regression configuration.
LOGISTIC_MAX_ITER = 2000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RNG = np.random.default_rng(RANDOM_STATE)


# ============================================================
# 2. DEVICE INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("FROZEN MINILM - FEW-SHOT EXPERIMENT")
print("=" * 70)

print("Device:", DEVICE)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    torch.cuda.empty_cache()


# ============================================================
# 3. LOAD SPLITS
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATA SPLITS")
print("=" * 70)

train_df = pd.read_csv(
    SPLIT_DIR / "train.csv",
    encoding="utf-8-sig",
)

validation_df = pd.read_csv(
    SPLIT_DIR / "validation.csv",
    encoding="utf-8-sig",
)

test_df = pd.read_csv(
    SPLIT_DIR / "test.csv",
    encoding="utf-8-sig",
)

print("Train:", train_df.shape)
print("Validation:", validation_df.shape)
print("Test:", test_df.shape)


# ============================================================
# 4. VALIDATE INPUT DATA
# ============================================================

required_columns = [
    TEXT_COLUMN,
    *LABEL_COLUMNS,
]

for split_name, split_df in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test", test_df),
]:

    missing = [
        col
        for col in required_columns
        if col not in split_df.columns
    ]

    if missing:

        raise ValueError(
            f"{split_name} is missing columns: {missing}"
        )

    if split_df[TEXT_COLUMN].isna().any():

        raise ValueError(
            f"{split_name} contains missing texts."
        )

    if split_df[LABEL_COLUMNS].isna().any().any():

        raise ValueError(
            f"{split_name} contains missing labels."
        )

    for label in LABEL_COLUMNS:

        values = set(
            split_df[label].unique()
        )

        if not values.issubset({0, 1}):

            raise ValueError(
                f"Invalid values in {split_name}/{label}: {values}"
            )

print("Input validation: PASSED")


# ============================================================
# 5. TEXT AND LABEL ARRAYS
# ============================================================

train_texts = (
    train_df[TEXT_COLUMN]
    .astype(str)
    .tolist()
)

validation_texts = (
    validation_df[TEXT_COLUMN]
    .astype(str)
    .tolist()
)

test_texts = (
    test_df[TEXT_COLUMN]
    .astype(str)
    .tolist()
)

y_train = train_df[LABEL_COLUMNS].to_numpy(dtype=np.int8)

y_validation = validation_df[LABEL_COLUMNS].to_numpy(dtype=np.int8)

y_test = test_df[LABEL_COLUMNS].to_numpy(dtype=np.int8)

print("\nLabel counts in Train:")

for i, label in enumerate(LABEL_COLUMNS):

    positive = int(y_train[:, i].sum())

    negative = len(y_train) - positive

    print(
        f"{label:12s}: "
        f"positive={positive:,} | "
        f"negative={negative:,}"
    )


# ============================================================
# 6. LOAD FROZEN MINILM
# ============================================================

print("\n" + "=" * 70)
print("LOADING FROZEN MINILM")
print("=" * 70)

model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE,
)

model.eval()

print("Model:", MODEL_NAME)
print("Embedding dimension:", model.get_sentence_embedding_dimension())


# ============================================================
# 7. EMBEDDING CACHE
# ============================================================

def get_text_fingerprint(texts):

    content = "\n".join(texts)

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def extract_embeddings(texts, split_name):

    cache_path = (
        EMBEDDING_DIR
        / f"{split_name}_embeddings.npy"
    )

    metadata_path = (
        EMBEDDING_DIR
        / f"{split_name}_metadata.json"
    )

    fingerprint = get_text_fingerprint(texts)

    if cache_path.exists() and metadata_path.exists():

        with open(
            metadata_path,
            "r",
            encoding="utf-8",
        ) as file:

            metadata = json.load(file)

        if (
            metadata.get("fingerprint") == fingerprint
            and metadata.get("model_name") == MODEL_NAME
            and metadata.get("number_of_rows") == len(texts)
        ):

            print(
                f"{split_name}: Loading cached embeddings."
            )

            embeddings = np.load(cache_path)

            if len(embeddings) == len(texts):

                return embeddings

    print(
        f"{split_name}: Extracting embeddings..."
    )

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = embeddings.astype(np.float32)

    np.save(
        cache_path,
        embeddings,
    )

    metadata = {

        "model_name": MODEL_NAME,

        "fingerprint": fingerprint,

        "number_of_rows": len(texts),

        "embedding_dimension": embeddings.shape[1],

        "normalized": True,

    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print(
        f"{split_name}: Embeddings saved."
    )

    return embeddings


# ============================================================
# 8. EXTRACT TRAIN / VALIDATION / TEST EMBEDDINGS
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING EMBEDDINGS")
print("=" * 70)

X_train = extract_embeddings(
    train_texts,
    "train",
)

X_validation = extract_embeddings(
    validation_texts,
    "validation",
)

X_test = extract_embeddings(
    test_texts,
    "test",
)

print("\nEmbedding shapes:")

print("Train:", X_train.shape)
print("Validation:", X_validation.shape)
print("Test:", X_test.shape)


# ============================================================
# 9. FEW-SHOT SAMPLE SELECTION
# ============================================================

def select_few_shot_indices(
    labels,
    shot_budget,
    random_state,
):
    """
    Select K positive and K negative samples.

    Selection is performed independently for each label.

    The same row can be selected for multiple labels.
    This is intentional for multilabel classification.

    Returns:
        dict[label_index] = selected row indices
    """

    rng = np.random.default_rng(random_state)

    selected_indices = {}

    for label_index, label_name in enumerate(LABEL_COLUMNS):

        positive_indices = np.where(
            labels[:, label_index] == 1
        )[0]

        negative_indices = np.where(
            labels[:, label_index] == 0
        )[0]

        if len(positive_indices) < shot_budget:

            raise ValueError(
                f"Not enough positive samples for {label_name}. "
                f"Available={len(positive_indices)}, "
                f"Required={shot_budget}"
            )

        if len(negative_indices) < shot_budget:

            raise ValueError(
                f"Not enough negative samples for {label_name}."
            )

        selected_positive = rng.choice(
            positive_indices,
            size=shot_budget,
            replace=False,
        )

        selected_negative = rng.choice(
            negative_indices,
            size=shot_budget,
            replace=False,
        )

        selected_indices[label_index] = np.concatenate(
            [
                selected_positive,
                selected_negative,
            ]
        )

    return selected_indices


# ============================================================
# 10. THRESHOLD OPTIMIZATION
# ============================================================

def find_best_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    if len(thresholds) == 0:

        return 0.5

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    best_index = int(
        np.argmax(f1_values)
    )

    return float(
        thresholds[best_index]
    )


# ============================================================
# 11. PROTOTYPE CLASSIFIER
# ============================================================

def prototype_scores(
    X_reference,
    y_reference,
    X_query,
):
    """
    Positive and negative class centroids.

    Since embeddings are normalized, dot product is cosine similarity.
    """

    positive_embeddings = X_reference[
        y_reference == 1
    ]

    negative_embeddings = X_reference[
        y_reference == 0
    ]

    positive_centroid = positive_embeddings.mean(axis=0)

    negative_centroid = negative_embeddings.mean(axis=0)

    positive_centroid /= (
        np.linalg.norm(positive_centroid) + 1e-12
    )

    negative_centroid /= (
        np.linalg.norm(negative_centroid) + 1e-12
    )

    positive_similarity = (
        X_query @ positive_centroid
    )

    negative_similarity = (
        X_query @ negative_centroid
    )

    # Larger scores indicate greater similarity to the
    # positive prototype than to the negative prototype.
    return (
        positive_similarity
        - negative_similarity
    )


# ============================================================
# 12. MODEL TRAINING AND VALIDATION
# ============================================================

def run_classifier(
    classifier_name,
    shot_budget,
    selected_indices,
):

    print("\n" + "-" * 70)

    print(
        f"Classifier: {classifier_name} | "
        f"Budget: {shot_budget}-shot"
    )

    validation_probabilities = np.zeros(
        (len(X_validation), len(LABEL_COLUMNS)),
        dtype=np.float64,
    )

    test_probabilities = np.zeros(
        (len(X_test), len(LABEL_COLUMNS)),
        dtype=np.float64,
    )

    selected_sample_counts = {}

    for label_index, label_name in enumerate(LABEL_COLUMNS):

        indices = selected_indices[label_index]

        X_reference = X_train[indices]

        y_reference = y_train[
            indices,
            label_index,
        ]

        selected_sample_counts[label_name] = {
            "positive": int(y_reference.sum()),
            "negative": int(len(y_reference) - y_reference.sum()),
            "total": int(len(y_reference)),
        }

        if classifier_name == "LogisticRegression":

            classifier = LogisticRegression(
                max_iter=LOGISTIC_MAX_ITER,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                solver="liblinear",
            )

            classifier.fit(
                X_reference,
                y_reference,
            )

            validation_scores = classifier.predict_proba(
                X_validation
            )[:, 1]

            test_scores = classifier.predict_proba(
                X_test
            )[:, 1]

        elif classifier_name == "KNN":

            neighbors = min(
                KNN_NEIGHBORS,
                len(X_reference),
            )

            classifier = KNeighborsClassifier(
                n_neighbors=neighbors,
                weights="distance",
                metric="cosine",
                algorithm="brute",
            )

            classifier.fit(
                X_reference,
                y_reference,
            )

            validation_scores = classifier.predict_proba(
                X_validation
            )[:, 1]

            test_scores = classifier.predict_proba(
                X_test
            )[:, 1]

        elif classifier_name == "Prototype":

            validation_scores = prototype_scores(
                X_reference,
                y_reference,
                X_validation,
            )

            test_scores = prototype_scores(
                X_reference,
                y_reference,
                X_test,
            )

        else:

            raise ValueError(
                f"Unknown classifier: {classifier_name}"
            )

        validation_probabilities[:, label_index] = (
            validation_scores
        )

        test_probabilities[:, label_index] = (
            test_scores
        )

        print(
            f"{label_name:12s}: "
            f"selected={len(indices)} samples"
        )

    # --------------------------------------------------------
    # Thresholds are selected using Validation only.
    # --------------------------------------------------------

    thresholds = np.zeros(
        len(LABEL_COLUMNS),
        dtype=np.float64,
    )

    for label_index in range(len(LABEL_COLUMNS)):

        thresholds[label_index] = find_best_threshold(
            y_validation[:, label_index],
            validation_probabilities[:, label_index],
        )

    validation_predictions = (
        validation_probabilities >= thresholds
    ).astype(np.int8)

    test_predictions = (
        test_probabilities >= thresholds
    ).astype(np.int8)

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    def calculate_metrics(y_true, y_pred, scores):

        return {

            "micro_precision": precision_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0,
            ),

            "micro_recall": recall_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0,
            ),

            "micro_f1": f1_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0,
            ),

            "macro_precision": precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

            "macro_recall": recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

            "macro_f1": f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

            "weighted_f1": f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            ),

            "hamming_loss": hamming_loss(
                y_true,
                y_pred,
            ),

            "subset_accuracy": accuracy_score(
                y_true,
                y_pred,
            ),

            "micro_average_precision": average_precision_score(
                y_true,
                scores,
                average="micro",
            ),

            "macro_average_precision": average_precision_score(
                y_true,
                scores,
                average="macro",
            ),

        }

    validation_metrics = calculate_metrics(
        y_validation,
        validation_predictions,
        validation_probabilities,
    )

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
        test_probabilities,
    )

    print("\nValidation Macro F1:", round(
        validation_metrics["macro_f1"], 4
    ))

    print("Validation Micro F1:", round(
        validation_metrics["micro_f1"], 4
    ))

    print("Test Macro F1:", round(
        test_metrics["macro_f1"], 4
    ))

    print("Test Micro F1:", round(
        test_metrics["micro_f1"], 4
    ))

    result = {

        "classifier": classifier_name,

        "shot_budget_per_class": shot_budget,

        "total_samples_per_label": shot_budget * 2,

        "validation_metrics": validation_metrics,

        "test_metrics": test_metrics,

        "thresholds": {
            label: float(thresholds[i])
            for i, label in enumerate(LABEL_COLUMNS)
        },

        "selected_sample_counts": selected_sample_counts,

    }

    # Save predictions and scores.
    prediction_df = pd.DataFrame(
        {
            "row_index": np.arange(len(test_df)),
            "true_labels": [
                "|".join(
                    np.array(LABEL_COLUMNS)[row == 1]
                )
                for row in y_test
            ],
        }
    )

    for i, label in enumerate(LABEL_COLUMNS):

        prediction_df[f"{label}_true"] = y_test[:, i]

        prediction_df[f"{label}_score"] = test_probabilities[:, i]

        prediction_df[f"{label}_pred"] = test_predictions[:, i]

    prediction_path = (
        OUTPUT_DIR
        / f"{classifier_name}_{shot_budget}shot_test_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig",
    )

    return result


# ============================================================
# 13. RUN ALL FEW-SHOT EXPERIMENTS
# ============================================================

print("\n" + "=" * 70)
print("STARTING FEW-SHOT EXPERIMENTS")
print("=" * 70)

CLASSIFIERS = [
    "LogisticRegression",
    "KNN",
    "Prototype",
]

all_results = []

for shot_budget in SHOT_BUDGETS:

    print("\n" + "#" * 70)

    print(
        f"SHOT BUDGET: {shot_budget}"
    )

    print("#" * 70)

    selected_indices = select_few_shot_indices(
        labels=y_train,
        shot_budget=shot_budget,
        random_state=RANDOM_STATE + shot_budget,
    )

    for classifier_name in CLASSIFIERS:

        result = run_classifier(
            classifier_name=classifier_name,
            shot_budget=shot_budget,
            selected_indices=selected_indices,
        )

        all_results.append(result)

        # Save intermediate results after every experiment.
        with open(
            OUTPUT_DIR / "few_shot_results.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                all_results,
                file,
                ensure_ascii=False,
                indent=4,
            )


# ============================================================
# 14. BUILD RESULTS TABLE
# ============================================================

print("\n" + "=" * 70)
print("BUILDING RESULTS TABLE")
print("=" * 70)

rows = []

for result in all_results:

    row = {

        "classifier": result["classifier"],

        "shot_budget": result["shot_budget_per_class"],

        "total_samples_per_label": result[
            "total_samples_per_label"
        ],

    }

    for metric, value in result["validation_metrics"].items():

        row[f"validation_{metric}"] = value

    for metric, value in result["test_metrics"].items():

        row[f"test_{metric}"] = value

    rows.append(row)


results_df = pd.DataFrame(rows)

results_df = results_df.sort_values(
    by="validation_macro_f1",
    ascending=False,
)

results_df.to_csv(
    OUTPUT_DIR / "few_shot_comparison.csv",
    index=False,
    encoding="utf-8-sig",
)

print(
    results_df.to_string(index=False)
)


# ============================================================
# 15. BEST VALIDATION MODEL
# ============================================================

best_result = max(
    all_results,
    key=lambda x: x["validation_metrics"]["macro_f1"],
)

print("\n" + "=" * 70)
print("BEST MODEL BASED ON VALIDATION MACRO F1")
print("=" * 70)

print("Classifier:", best_result["classifier"])

print(
    "Shot budget:",
    best_result["shot_budget_per_class"],
)

print(
    "Validation Macro F1:",
    round(
        best_result["validation_metrics"]["macro_f1"],
        4,
    ),
)

print(
    "Test Macro F1:",
    round(
        best_result["test_metrics"]["macro_f1"],
        4,
    ),
)

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nFEW-SHOT EXPERIMENTS COMPLETED.")

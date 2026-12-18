
import pandas as pd
import numpy as np
import scipy.sparse as sp
import joblib
import json
import time

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

SPLIT_DIR = PROJECT_ROOT / "datasets" / "processed" / "splits"

FEATURE_DIR = PROJECT_ROOT / "features" / "classical"

VECTORIZER_DIR = PROJECT_ROOT / "models" / "feature_extractors"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)
VECTORIZER_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "text_classical"

LABEL_COLUMNS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

SPLITS = {
    "train": SPLIT_DIR / "train.csv",
    "validation": SPLIT_DIR / "validation.csv",
    "test": SPLIT_DIR / "test.csv"
}

# Feature extraction settings

WORD_CONFIG = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "max_features": 100000,
    "sublinear_tf": True,
    "norm": "l2",
    "dtype": np.float32
}

CHAR_CONFIG = {
    "analyzer": "char",
    "ngram_range": (2, 5),
    "min_df": 2,
    "max_df": 0.95,
    "max_features": 100000,
    "sublinear_tf": True,
    "norm": "l2",
    "dtype": np.float32
}

CHAR_WB_CONFIG = {
    "analyzer": "char_wb",
    "ngram_range": (2, 5),
    "min_df": 2,
    "max_df": 0.95,
    "max_features": 100000,
    "sublinear_tf": True,
    "norm": "l2",
    "dtype": np.float32
}


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA SPLITS")
print("=" * 70)

start_time = time.time()

data = {}

for split_name, file_path in SPLITS.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing split file: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [TEXT_COLUMN] + LABEL_COLUMNS

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{split_name}: Missing columns {missing_columns}"
        )

    if df[TEXT_COLUMN].isna().any():
        raise ValueError(
            f"{split_name}: Missing text values found."
        )

    texts = df[TEXT_COLUMN].astype(str).tolist()

    if any(not text.strip() for text in texts):
        raise ValueError(
            f"{split_name}: Empty text values found."
        )

    data[split_name] = {
        "df": df,
        "texts": texts
    }

    print(
        f"{split_name.capitalize():12s}: "
        f"{len(df):,} samples"
    )

print("\nLabel distribution:")

for split_name, split_data in data.items():

    df = split_data["df"]

    print(f"\n{split_name.upper()}")

    for label in LABEL_COLUMNS:

        positives = int(df[label].sum())
        negatives = len(df) - positives

        print(
            f"{label:12s} "
            f"Positive={positives:6,} | "
            f"Negative={negatives:6,}"
        )


# ============================================================
# 3. FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_features(name, config):

    print("\n" + "=" * 70)
    print(f"EXTRACTING {name.upper()} FEATURES")
    print("=" * 70)

    feature_start = time.time()

    vectorizer = TfidfVectorizer(**config)

    # Fit ONLY on training data

    X_train = vectorizer.fit_transform(
        data["train"]["texts"]
    )

    # Transform validation and test

    X_validation = vectorizer.transform(
        data["validation"]["texts"]
    )

    X_test = vectorizer.transform(
        data["test"]["texts"]
    )

    matrices = {
        "train": X_train,
        "validation": X_validation,
        "test": X_test
    }

    # Save vectorizer

    vectorizer_path = (
        VECTORIZER_DIR / f"{name}_vectorizer.joblib"
    )

    joblib.dump(vectorizer, vectorizer_path)

    # Save matrices

    output_dir = FEATURE_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, matrix in matrices.items():

        output_path = (
            output_dir / f"X_{split_name}.npz"
        )

        sp.save_npz(output_path, matrix)

    # Feature statistics

    feature_count = X_train.shape[1]

    print(f"\nFeature count: {feature_count:,}")

    print(
        f"Vocabulary size: "
        f"{len(vectorizer.vocabulary_):,}"
    )

    for split_name, matrix in matrices.items():

        total_elements = (
            matrix.shape[0] * matrix.shape[1]
        )

        sparsity = (
            1 - matrix.nnz / total_elements
        ) * 100

        density = 100 - sparsity

        file_size = (
            output_dir / f"X_{split_name}.npz"
        ).stat().st_size / (1024 ** 2)

        print(
            f"{split_name.capitalize():12s} | "
            f"Shape={matrix.shape} | "
            f"NNZ={matrix.nnz:,} | "
            f"Sparsity={sparsity:.5f}% | "
            f"Density={density:.5f}% | "
            f"File={file_size:.2f} MB"
        )

    elapsed = time.time() - feature_start

    print(f"\nExtraction time: {elapsed:.2f} seconds")

    return matrices, vectorizer


# ============================================================
# 4. WORD TF-IDF
# ============================================================

word_matrices, word_vectorizer = extract_features(
    "word",
    WORD_CONFIG
)


# ============================================================
# 5. CHARACTER TF-IDF
# ============================================================

char_matrices, char_vectorizer = extract_features(
    "char",
    CHAR_CONFIG
)


# ============================================================
# 6. CHARACTER WB TF-IDF
# ============================================================

char_wb_matrices, char_wb_vectorizer = extract_features(
    "char_wb",
    CHAR_WB_CONFIG
)


# ============================================================
# 7. COMBINED WORD + CHARACTER
# ============================================================

print("\n" + "=" * 70)
print("CREATING WORD + CHARACTER FEATURES")
print("=" * 70)

combined_dir = FEATURE_DIR / "word_char"
combined_dir.mkdir(parents=True, exist_ok=True)

word_char_matrices = {}

for split_name in ["train", "validation", "test"]:

    X_combined = sp.hstack(
        [
            word_matrices[split_name],
            char_matrices[split_name]
        ],
        format="csr",
        dtype=np.float32
    )

    word_char_matrices[split_name] = X_combined

    sp.save_npz(
        combined_dir / f"X_{split_name}.npz",
        X_combined
    )

    print(
        f"{split_name.capitalize():12s}: "
        f"{X_combined.shape}"
    )


# ============================================================
# 8. COMBINED WORD + CHARACTER WB
# ============================================================

print("\n" + "=" * 70)
print("CREATING WORD + CHARACTER WB FEATURES")
print("=" * 70)

combined_wb_dir = FEATURE_DIR / "word_char_wb"
combined_wb_dir.mkdir(parents=True, exist_ok=True)

word_char_wb_matrices = {}

for split_name in ["train", "validation", "test"]:

    X_combined = sp.hstack(
        [
            word_matrices[split_name],
            char_wb_matrices[split_name]
        ],
        format="csr",
        dtype=np.float32
    )

    word_char_wb_matrices[split_name] = X_combined

    sp.save_npz(
        combined_wb_dir / f"X_{split_name}.npz",
        X_combined
    )

    print(
        f"{split_name.capitalize():12s}: "
        f"{X_combined.shape}"
    )


# ============================================================
# 9. SAVE LABEL ARRAYS
# ============================================================

print("\n" + "=" * 70)
print("SAVING LABEL ARRAYS")
print("=" * 70)

label_dir = FEATURE_DIR / "labels"
label_dir.mkdir(parents=True, exist_ok=True)

for split_name, split_data in data.items():

    y = (
        split_data["df"][LABEL_COLUMNS]
        .astype(np.int8)
        .values
    )

    np.save(
        label_dir / f"y_{split_name}.npy",
        y
    )

    print(
        f"{split_name.capitalize():12s}: "
        f"Shape={y.shape}"
    )


# ============================================================
# 10. SAVE FEATURE METADATA
# ============================================================

feature_metadata = {

    "text_column": TEXT_COLUMN,

    "labels": LABEL_COLUMNS,

    "training_samples": len(data["train"]["texts"]),

    "validation_samples": len(data["validation"]["texts"]),

    "test_samples": len(data["test"]["texts"]),

    "feature_sets": {

        "word": {
            "analyzer": "word",
            "ngram_range": [1, 2],
            "features": int(word_matrices["train"].shape[1])
        },

        "char": {
            "analyzer": "char",
            "ngram_range": [2, 5],
            "features": int(char_matrices["train"].shape[1])
        },

        "char_wb": {
            "analyzer": "char_wb",
            "ngram_range": [2, 5],
            "features": int(char_wb_matrices["train"].shape[1])
        },

        "word_char": {
            "features": int(word_char_matrices["train"].shape[1])
        },

        "word_char_wb": {
            "features": int(word_char_wb_matrices["train"].shape[1])
        }
    },

    "fit_policy": "Vectorizers fitted on training data only",

    "dtype": "float32"
}

metadata_path = FEATURE_DIR / "feature_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:

    json.dump(
        feature_metadata,
        file,
        ensure_ascii=False,
        indent=4
    )


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

total_time = time.time() - start_time

print("\n" + "=" * 70)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 70)

print("\nFEATURE SET SUMMARY")

feature_sets = {
    "Word": word_matrices,
    "Character": char_matrices,
    "Character WB": char_wb_matrices,
    "Word + Character": word_char_matrices,
    "Word + Character WB": word_char_wb_matrices
}

for name, matrices in feature_sets.items():

    print(
        f"{name:25s} "
        f"Features={matrices['train'].shape[1]:,} | "
        f"Train={matrices['train'].shape}"
    )

print(f"\nTotal execution time: {total_time / 60:.2f} minutes")

print(f"\nFeature directory: {FEATURE_DIR}")

print(f"Vectorizer directory: {VECTORIZER_DIR}")

print(f"Metadata: {metadata_path}")

print("\nAll feature sets were fitted using TRAIN only.")
print("Validation and Test were transformed without fitting.")

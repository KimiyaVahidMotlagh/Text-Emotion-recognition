
import pandas as pd
import numpy as np

from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "preprocessed_classical_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TEXT_COLUMN = "text_classical"

LABEL_COLUMNS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

SOURCE_COLUMN = "source"
ORIGINAL_SPLIT_COLUMN = "original_split"

RANDOM_STATE = 42


# ============================================================
# 3. CUSTOM MULTI-LABEL STRATIFIED SPLIT
# ============================================================

def multilabel_split(data, test_size, random_state=42):

    """
    Custom iterative multi-label stratification.

    Attempts to preserve the positive-label proportions
    while creating two splits with the requested sizes.

    No external stratification package is required.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    n_samples = len(data)

    if n_samples < 2:
        raise ValueError("Not enough samples for splitting.")

    rng = np.random.default_rng(random_state)

    Y = data[LABEL_COLUMNS].to_numpy(dtype=np.int8)

    n_test = int(np.ceil(n_samples * test_size))
    n_train = n_samples - n_test

    # Desired number of positive labels in each split
    desired_test = Y.sum(axis=0).astype(float) * test_size

    desired_train = Y.sum(axis=0).astype(float) * (1 - test_size)

    desired = np.vstack([
        desired_train,
        desired_test
    ])

    # Remaining capacities
    capacities = np.array([
        n_train,
        n_test
    ], dtype=int)

    # -1 = unassigned, 0 = train, 1 = test
    assignments = np.full(n_samples, -1, dtype=int)

    # Randomized order for reproducibility
    random_order = rng.permutation(n_samples)

    # Remaining sample indices
    unassigned = set(random_order.tolist())

    while unassigned:

        remaining_indices = np.array(
            list(unassigned),
            dtype=int
        )

        remaining_labels = Y[remaining_indices]

        label_counts = remaining_labels.sum(axis=0)

        active_labels = np.where(label_counts > 0)[0]

        if len(active_labels) == 0:
            break

        # Select the rarest remaining positive label
        rarest_label = active_labels[
            np.argmin(label_counts[active_labels])
        ]

        # Samples containing this label
        candidate_indices = remaining_indices[
            remaining_labels[:, rarest_label] == 1
        ]

        candidate_indices = rng.permutation(candidate_indices)

        for sample_idx in candidate_indices:

            if sample_idx not in unassigned:
                continue

            sample_labels = Y[sample_idx]

            available_folds = np.where(capacities > 0)[0]

            if len(available_folds) == 0:
                raise RuntimeError(
                    "No available capacity during splitting."
                )

            # Prioritize the fold with the largest unmet
            # demand for the selected rare label.
            fold_scores = []

            for fold in available_folds:

                label_demand = desired[fold, rarest_label]

                capacity_ratio = (
                    capacities[fold]
                    / max(
                        1,
                        n_train if fold == 0 else n_test
                    )
                )

                fold_scores.append(
                    (label_demand, capacity_ratio)
                )

            max_demand = max(
                score[0] for score in fold_scores
            )

            best_folds = [
                fold
                for fold, score in zip(
                    available_folds,
                    fold_scores
                )
                if np.isclose(score[0], max_demand)
            ]

            if len(best_folds) > 1:

                max_capacity_ratio = max(
                    fold_scores[
                        list(available_folds).index(fold)
                    ][1]
                    for fold in best_folds
                )

                best_folds = [
                    fold
                    for fold in best_folds
                    if np.isclose(
                        fold_scores[
                            list(available_folds).index(fold)
                        ][1],
                        max_capacity_ratio
                    )
                ]

            selected_fold = int(
                rng.choice(best_folds)
            )

            assignments[sample_idx] = selected_fold

            capacities[selected_fold] -= 1

            desired[selected_fold] -= sample_labels

            unassigned.remove(int(sample_idx))

            # Update desired label demand in both folds
            # without allowing negative demand to influence
            # future choices.
            desired = np.maximum(desired, 0)

            if len(unassigned) == 0:
                break

    # Assign remaining zero-label samples or samples
    # not assigned during the label iteration.
    remaining_indices = np.array(
        list(unassigned),
        dtype=int
    )

    remaining_indices = rng.permutation(remaining_indices)

    for sample_idx in remaining_indices:

        available_folds = np.where(capacities > 0)[0]

        if len(available_folds) == 0:
            raise RuntimeError(
                "Unable to assign all remaining samples."
            )

        # Fill the fold with the greater remaining capacity.
        max_capacity = capacities[available_folds].max()

        best_folds = available_folds[
            capacities[available_folds] == max_capacity
        ]

        selected_fold = int(
            rng.choice(best_folds)
        )

        assignments[sample_idx] = selected_fold

        capacities[selected_fold] -= 1

    if np.any(assignments == -1):
        raise RuntimeError(
            "Some samples were not assigned."
        )

    train_indices = np.where(assignments == 0)[0]
    test_indices = np.where(assignments == 1)[0]

    train_data = data.iloc[train_indices].copy()
    test_data = data.iloc[test_indices].copy()

    return train_data, test_data


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("=" * 65)
print("LOADING PREPROCESSED DATASET")
print("=" * 65)

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input dataset not found:\n{INPUT_PATH}"
    )

df = pd.read_csv(
    INPUT_PATH,
    encoding="utf-8-sig"
)

print("Dataset shape:", df.shape)

print("\nSource distribution:")
print(df[SOURCE_COLUMN].value_counts(dropna=False))

print("\nOriginal split distribution:")
print(df[ORIGINAL_SPLIT_COLUMN].value_counts(dropna=False))


# ============================================================
# 5. VALIDATE DATASET & REMOVE DUPLICATES
# ============================================================

print("\n" + "=" * 65)
print("VALIDATING DATASET")
print("=" * 65)

required_columns = [
    TEXT_COLUMN,
    SOURCE_COLUMN,
    ORIGINAL_SPLIT_COLUMN,
    *LABEL_COLUMNS
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# ------------------------------------------------------------
# 5.1 Validate labels
# ------------------------------------------------------------

for label in LABEL_COLUMNS:

    df[label] = pd.to_numeric(
        df[label],
        errors="raise"
    )

    if df[label].isna().any():
        raise ValueError(
            f"Missing values in label: {label}"
        )

    if not df[label].isin([0, 1]).all():
        raise ValueError(
            f"Invalid values in label: {label}"
        )


# ------------------------------------------------------------
# 5.2 Check missing texts
# ------------------------------------------------------------

print("\nChecking missing texts...")

missing_texts = df[TEXT_COLUMN].isna().sum()

print("Missing texts:", missing_texts)

df = df.dropna(
    subset=[TEXT_COLUMN]
).copy()

df[TEXT_COLUMN] = (
    df[TEXT_COLUMN]
    .astype(str)
    .str.strip()
)

df = df[
    df[TEXT_COLUMN] != ""
].copy()


# ------------------------------------------------------------
# 5.3 Remove duplicate texts
# ------------------------------------------------------------

print("\nChecking duplicate texts...")

original_count = len(df)

duplicate_mask = df.duplicated(
    subset=[TEXT_COLUMN],
    keep="first"
)

duplicate_count = int(
    duplicate_mask.sum()
)

print("Samples before deduplication:", original_count)
print("Duplicate samples found:", duplicate_count)

duplicates_df = df.loc[
    duplicate_mask
].copy()

if duplicate_count > 0:

    duplicates_df.to_csv(
        OUTPUT_DIR / "removed_duplicates.csv",
        index=False,
        encoding="utf-8-sig"
    )

df = df.drop_duplicates(
    subset=[TEXT_COLUMN],
    keep="first"
).reset_index(drop=True)

removed_count = original_count - len(df)

print("Removed samples:", removed_count)
print("Remaining samples:", len(df))

if df[TEXT_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate texts still exist!"
    )


# ------------------------------------------------------------
# 5.4 Check source and split values
# ------------------------------------------------------------

if df[SOURCE_COLUMN].isna().any():
    raise ValueError("Missing source values detected.")

if df[ORIGINAL_SPLIT_COLUMN].isna().any():
    raise ValueError("Missing original_split values detected.")

df[SOURCE_COLUMN] = (
    df[SOURCE_COLUMN].astype(str).str.strip()
)

df[ORIGINAL_SPLIT_COLUMN] = (
    df[ORIGINAL_SPLIT_COLUMN].astype(str).str.strip()
)

print("\nSource distribution after deduplication:")
print(df[SOURCE_COLUMN].value_counts())

print("\nOriginal split distribution:")
print(df[ORIGINAL_SPLIT_COLUMN].value_counts())

print("\nDataset validation completed.")


# ============================================================
# 6. SEPARATE SOURCES
# ============================================================

print("\n" + "=" * 65)
print("SEPARATING DATA SOURCES")
print("=" * 65)

arman = df[
    df[SOURCE_COLUMN].str.lower() == "armanemo"
].copy()

emopars = df[
    df[SOURCE_COLUMN].str.lower() == "emopars"
].copy()

if len(arman) + len(emopars) != len(df):
    unexpected_sources = sorted(
        set(df[SOURCE_COLUMN].str.lower())
        - {"armanemo", "emopars"}
    )

    raise ValueError(
        f"Unexpected source names: {unexpected_sources}"
    )

print("ArmanEmo:", len(arman))
print("EmoPars:", len(emopars))


# ============================================================
# 7. ARMANEMO SPLIT
# ============================================================

print("\n" + "=" * 65)
print("ARMANEMO SPLITTING")
print("=" * 65)

arman_train_original = arman[
    arman[ORIGINAL_SPLIT_COLUMN].str.lower() == "train"
].copy()

arman_test_official = arman[
    arman[ORIGINAL_SPLIT_COLUMN].str.lower() == "test"
].copy()

if len(arman_train_original) < 2:
    raise ValueError(
        "ArmanEmo official training set is too small."
    )

if len(arman_test_official) == 0:
    raise ValueError(
        "ArmanEmo official test set is empty."
    )

if (
    len(arman_train_original) + len(arman_test_official)
    != len(arman)
):
    raise ValueError(
        "Unexpected original_split values in ArmanEmo."
    )

# 90% Train / 10% Validation
arman_train, arman_validation = multilabel_split(
    arman_train_original,
    test_size=0.10,
    random_state=RANDOM_STATE
)

# Preserve official test data
arman_test = arman_test_official.copy()

print("ArmanEmo Train:", len(arman_train))
print("ArmanEmo Validation:", len(arman_validation))
print("ArmanEmo Official Test:", len(arman_test))


# ============================================================
# 8. EMOPARS SPLIT
# ============================================================

print("\n" + "=" * 65)
print("EMOPARS SPLITTING")
print("=" * 65)

if len(emopars) < 2:
    raise ValueError("EmoPars dataset is too small.")

if not (
    emopars[ORIGINAL_SPLIT_COLUMN]
    .str.lower()
    .eq("not_applicable")
    .all()
):
    raise ValueError(
        "Unexpected original_split values in EmoPars."
    )

# First: 80% remaining / 20% Test
emopars_remaining, emopars_test = multilabel_split(
    emopars,
    test_size=0.20,
    random_state=RANDOM_STATE
)

# Second: 87.5% Train / 12.5% Validation
emopars_train, emopars_validation = multilabel_split(
    emopars_remaining,
    test_size=0.125,
    random_state=RANDOM_STATE + 1
)

print("EmoPars Train:", len(emopars_train))
print("EmoPars Validation:", len(emopars_validation))
print("EmoPars Test:", len(emopars_test))


# ============================================================
# 9. COMBINE SPLITS
# ============================================================

print("\n" + "=" * 65)
print("COMBINING SPLITS")
print("=" * 65)

train_df = pd.concat(
    [arman_train, emopars_train],
    ignore_index=True
)

validation_df = pd.concat(
    [arman_validation, emopars_validation],
    ignore_index=True
)

test_df = pd.concat(
    [arman_test, emopars_test],
    ignore_index=True
)

# Shuffle rows inside each split
train_df = train_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

validation_df = validation_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

test_df = test_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


# ============================================================
# 10. LEAKAGE CHECK
# ============================================================

print("\n" + "=" * 65)
print("CHECKING DATA LEAKAGE")
print("=" * 65)

train_texts = set(train_df[TEXT_COLUMN])
validation_texts = set(validation_df[TEXT_COLUMN])
test_texts = set(test_df[TEXT_COLUMN])

train_val_overlap = train_texts & validation_texts
train_test_overlap = train_texts & test_texts
val_test_overlap = validation_texts & test_texts

print("Train / Validation overlap:", len(train_val_overlap))
print("Train / Test overlap:", len(train_test_overlap))
print("Validation / Test overlap:", len(val_test_overlap))

if (
    train_val_overlap
    or train_test_overlap
    or val_test_overlap
):
    raise ValueError("Data leakage detected!")


# ============================================================
# 11. LABEL DISTRIBUTION REPORT
# ============================================================

def print_label_report(name, data):

    print("\n" + "-" * 65)
    print(name)
    print("-" * 65)

    print("Samples:", len(data))

    for label in LABEL_COLUMNS:

        positive = int(data[label].sum())

        percentage = (
            positive / len(data) * 100
            if len(data) > 0 else 0
        )

        print(
            f"{label:12s}: "
            f"{positive:6d} "
            f"({percentage:.2f}%)"
        )

    zero_label_count = int(
        (data[LABEL_COLUMNS].sum(axis=1) == 0).sum()
    )

    print(
        "Zero-label samples:",
        zero_label_count
    )


print_label_report("TRAIN", train_df)
print_label_report("VALIDATION", validation_df)
print_label_report("TEST", test_df)


# ============================================================
# 12. SOURCE DISTRIBUTION REPORT
# ============================================================

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", validation_df),
    ("TEST", test_df)
]:

    print("\n" + name + " SOURCE DISTRIBUTION")

    print(
        data[SOURCE_COLUMN].value_counts()
    )


# ============================================================
# 13. SAVE SPLITS
# ============================================================

print("\n" + "=" * 65)
print("SAVING DATA SPLITS")
print("=" * 65)

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False,
    encoding="utf-8-sig"
)

validation_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

total_split_samples = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

print("\n" + "=" * 65)
print("SPLITTING COMPLETED")
print("=" * 65)

print("Original samples after deduplication:", len(df))
print("Total split samples:", total_split_samples)

print("Train:", len(train_df))
print("Validation:", len(validation_df))
print("Test:", len(test_df))

print(
    "All samples preserved:",
    total_split_samples == len(df)
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("train.csv")
print("validation.csv")
print("test.csv")
print("removed_duplicates.csv (if duplicates existed)")

print("\nDONE!")

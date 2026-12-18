
import pandas as pd
import numpy as np
import re
import unicodedata

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================


from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASETS_ROOT = PROJECT_ROOT / "datasets"

ARMAN_TRAIN_PATH = (
    DATASETS_ROOT / "raw" / "ArmanEmo" / "train.tsv"
)

ARMAN_TEST_PATH = (
    DATASETS_ROOT / "raw" / "ArmanEmo" / "test.tsv"
)

EMOPARS_PATH = (
    DATASETS_ROOT / "raw" / "EmoPars" / "dataset.csv"
)

OUTPUT_PATH = (
    DATASETS_ROOT / "processed" /
    "unified_emotion_dataset.csv"
)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("PROJECT_ROOT type:", type(PROJECT_ROOT))

print("OUTPUT_PATH:", OUTPUT_PATH)
print("OUTPUT_PATH type:", type(OUTPUT_PATH))


EMOTIONS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

EMOPARS_THRESHOLD = 3

RANDOM_STATE = 42


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove whitespace at beginning and end
    text = text.strip()

    return text


def normalize_for_comparison(text):

    text = normalize_text(text)

    return text.casefold()


# ============================================================
# PROCESS ARMANEMO
# ============================================================

print("\n" + "=" * 60)
print("PROCESSING ARMANEMO")
print("=" * 60)


arman_train = pd.read_csv(
    ARMAN_TRAIN_PATH,
    sep="\t",
    header=None,
    names=["text", "label"],
    encoding="utf-8"
)

arman_test = pd.read_csv(
    ARMAN_TEST_PATH,
    sep="\t",
    header=None,
    names=["text", "label"],
    encoding="utf-8"
)

print("Train rows:", len(arman_train))
print("Test rows:", len(arman_test))


# Preserve original split information

arman_train["original_split"] = "train"
arman_test["original_split"] = "test"


arman_raw = pd.concat(
    [arman_train, arman_test],
    ignore_index=True
)


print("\nOriginal ArmanEmo labels:")
print(arman_raw["label"].value_counts())


# Normalize labels

arman_raw["label"] = (
    arman_raw["label"]
    .astype(str)
    .str.strip()
    .str.upper()
)


ARMAN_LABEL_MAPPING = {
    "ANGRY": "anger",
    "FEAR": "fear",
    "HAPPY": "happiness",
    "SAD": "sadness",
    "HATE": "disgust"
}



valid_arman_labels = (
    set(ARMAN_LABEL_MAPPING.keys()) |
    {"OTHER", "SURPRISE"}
)

unknown_labels = (
    set(arman_raw["label"].unique()) -
    valid_arman_labels
)

if unknown_labels:
    raise ValueError(
        f"Unknown ArmanEmo labels: {unknown_labels}"
    )

# Remove SURPRISE samples completely
surprise_count = (
    arman_raw["label"] == "SURPRISE"
).sum()

arman_raw = arman_raw[
    arman_raw["label"] != "SURPRISE"
].copy()

print("Removed SURPRISE samples:", surprise_count)
print("Remaining ArmanEmo samples:", len(arman_raw))



# Normalize text

arman_raw["text"] = arman_raw["text"].apply(
    normalize_text
)


# Remove empty texts

arman_raw = arman_raw[
    arman_raw["text"] != ""
].copy()


# Create multi-label columns

for emotion in EMOTIONS:
    arman_raw[emotion] = 0


for original_label, target_emotion in ARMAN_LABEL_MAPPING.items():

    mask = arman_raw["label"] == original_label

    arman_raw.loc[mask, target_emotion] = 1


# OTHER remains all zeros

arman_raw["language"] = "fa"
arman_raw["source"] = "ArmanEmo"


arman_processed = arman_raw[
    [
        "text",
        "language",
        "source",
        "original_split"
    ] + EMOTIONS
].copy()


print("\nArmanEmo processed rows:", len(arman_processed))

print(
    "ArmanEmo zero-label samples:",
    (arman_processed[EMOTIONS].sum(axis=1) == 0).sum()
)


# ============================================================
# PROCESS EMOPARS
# ============================================================

print("\n" + "=" * 60)
print("PROCESSING EMOPARS")
print("=" * 60)


emopars_raw = pd.read_csv(
    EMOPARS_PATH,
    encoding="utf-8"
)


print("Original shape:", emopars_raw.shape)

print("\nEmoPars columns:")
print(emopars_raw.columns.tolist())


# Required columns

EMOPARS_REQUIRED_COLUMNS = [
    "text",
    "Anger",
    "Fear",
    "Happiness",
    "Sadness",
    "Hatred",
    "Wonder"
]


missing_columns = (
    set(EMOPARS_REQUIRED_COLUMNS) -
    set(emopars_raw.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing EmoPars columns: {missing_columns}"
    )


# Normalize text

emopars_raw["text"] = emopars_raw["text"].apply(
    normalize_text
)


# Remove empty texts

emopars_raw = emopars_raw[
    emopars_raw["text"] != ""
].copy()


# Convert emotion scores to numeric

EMOPARS_SCORE_COLUMNS = [
    "Anger",
    "Fear",
    "Happiness",
    "Sadness",
    "Hatred",
    "Wonder"
]


for column in EMOPARS_SCORE_COLUMNS:

    emopars_raw[column] = pd.to_numeric(
        emopars_raw[column],
        errors="coerce"
    )


if emopars_raw[EMOPARS_SCORE_COLUMNS].isna().any().any():

    raise ValueError(
        "EmoPars contains missing or non-numeric emotion scores."
    )


# Validate score range

for column in EMOPARS_SCORE_COLUMNS:

    invalid_scores = ~emopars_raw[column].between(0, 5)

    if invalid_scores.any():

        raise ValueError(
            f"Invalid scores found in EmoPars column: {column}"
        )


# Create target emotion labels

emopars_processed = pd.DataFrame()

emopars_processed["text"] = emopars_raw["text"]

emopars_processed["language"] = "fa"

emopars_processed["source"] = "EmoPars"

emopars_processed["original_split"] = "not_applicable"


EMOPARS_MAPPING = {
    "Anger": "anger",
    "Fear": "fear",
    "Happiness": "happiness",
    "Sadness": "sadness",
    "Hatred": "disgust"
}


for original_emotion, target_emotion in EMOPARS_MAPPING.items():

    emopars_processed[target_emotion] = (
        emopars_raw[original_emotion] >= EMOPARS_THRESHOLD
    ).astype(int)


print("\nEmoPars processed rows:", len(emopars_processed))

print(
    "EmoPars zero-label samples:",
    (emopars_processed[EMOTIONS].sum(axis=1) == 0).sum()
)


# Wonder is intentionally excluded.
# Surprise is not part of this project.


# ============================================================
# MERGE DATASETS
# ============================================================

print("\n" + "=" * 60)
print("MERGING PERSIAN DATASETS")
print("=" * 60)


all_data = pd.concat(
    [
        arman_processed,
        emopars_processed
    ],
    ignore_index=True
)


print("Total before deduplication:", len(all_data))


# ============================================================
# DATA CLEANING
# ============================================================

print("\nNormalizing texts...")


all_data["text"] = all_data["text"].apply(
    normalize_text
)

all_data["normalized_text"] = (
    all_data["text"].apply(normalize_for_comparison)
)


# Remove empty normalized texts

all_data = all_data[
    all_data["normalized_text"] != ""
].copy()


# ============================================================
# DEDUPLICATION
# ============================================================

print("\nRemoving duplicate texts...")


def merge_source_names(values):

    sources = sorted(
        set(
            value
            for item in values
            for value in str(item).split("|")
        )
    )

    return "|".join(sources)


def merge_split_names(values):

    splits = set(
        value
        for item in values
        for value in str(item).split("|")
    )

    # If any occurrence belongs to the official test set,
    # preserve the test status to avoid train/test leakage.

    if "test" in splits:
        return "test"

    if "train" in splits:
        return "train"

    return "not_applicable"


# Group duplicate texts.
# Combine labels using logical OR (maximum).
# Combine source names.
# Preserve test status if a duplicate appears in ArmanEmo test.

aggregation_rules = {
    "text": "first",
    "language": "first",
    "source": merge_source_names,
    "original_split": merge_split_names
}

for emotion in EMOTIONS:
    aggregation_rules[emotion] = "max"


final_data = (
    all_data
    .groupby(
        ["language", "normalized_text"],
        as_index=False,
        sort=False
    )
    .agg(aggregation_rules)
)


final_data = final_data.drop(
    columns=["normalized_text"]
)


print("Total after deduplication:", len(final_data))


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("VALIDATING FINAL DATASET")
print("=" * 60)


# Check missing values

print("\nMissing values:")
print(final_data.isnull().sum())


# Check duplicate texts

duplicate_count = final_data.duplicated(
    subset=["language", "text"]
).sum()

print("\nDuplicate texts remaining:", duplicate_count)


# Check binary labels

for emotion in EMOTIONS:

    invalid_values = set(
        final_data[emotion].dropna().unique()
    ) - {0, 1}

    if invalid_values:

        raise ValueError(
            f"Invalid labels in {emotion}: {invalid_values}"
        )


# Check language

if not (final_data["language"] == "fa").all():

    raise ValueError(
        "Non-Persian data found in final dataset."
    )


# Check missing text

if final_data["text"].isna().any():

    raise ValueError("Missing text values found.")


if duplicate_count > 0:

    raise ValueError("Duplicate texts remain.")


# ============================================================
# SHUFFLE AND SAVE
# ============================================================

final_data = final_data.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


final_data.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("DATASET MERGE COMPLETED SUCCESSFULLY")
print("=" * 60)


print("\nFinal shape:")
print(final_data.shape)


print("\nFinal columns:")
print(final_data.columns.tolist())


print("\nSource distribution:")
print(final_data["source"].value_counts())


print("\nOriginal split distribution:")
print(final_data["original_split"].value_counts())


print("\nEmotion distribution:")

for emotion in EMOTIONS:

    positive = int(final_data[emotion].sum())

    negative = len(final_data) - positive

    percentage = (
        positive / len(final_data)
    ) * 100

    print(
        f"{emotion:12} | "
        f"Positive: {positive:7} | "
        f"Negative: {negative:7} | "
        f"Positive %: {percentage:.2f}%"
    )


# Multi-label distribution

final_data["active_emotions"] = (
    final_data[EMOTIONS].sum(axis=1)
)


print("\nMulti-label distribution:")
print(
    final_data["active_emotions"].value_counts().sort_index()
)


# Zero-label samples by source

print("\nZero-label samples by source:")

zero_label_data = final_data[
    final_data[EMOTIONS].sum(axis=1) == 0
]

print(
    zero_label_data["source"].value_counts()
)


# Samples by original split

print("\nSamples by original split:")

print(
    final_data["original_split"].value_counts()
)


# Language validation

print("\nLanguage distribution:")
print(final_data["language"].value_counts())


# Save final dataset without temporary analysis column

final_data = final_data.drop(
    columns=["active_emotions"]
)

final_data.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


print("\nOutput saved to:")
print(OUTPUT_PATH)

print("\nFinal dataset is ready for Persian emotion recognition.")

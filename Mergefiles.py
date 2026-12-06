
import pandas as pd
import numpy as np
import os
import re
import unicodedata


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = "D:\\MAFirstTerm\\KalanDade"

GOEMOTIONS_DIR = os.path.join(
    BASE_DIR, "datasets", "raw", "GoEmotions"
)

ARMANEMO_DIR = os.path.join(
    BASE_DIR, "datasets", "raw", "ArmanEmo"
)

EMOPARS_DIR = os.path.join(
    BASE_DIR, "datasets", "raw", "EmoPars"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "datasets", "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "unified_emotion_dataset.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Standard emotion labels
EMOTIONS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust",
    "surprise"
]

# GoEmotions: minimum number of annotator votes
GOEMOTIONS_THRESHOLD = 2

# EmoPars: minimum votes out of 5
EMOPARS_THRESHOLD = 3

RANDOM_STATE = 42


# =========================================================
# 2. TEXT NORMALIZATION
# =========================================================

def normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Normalize whitespace without removing Persian ZWNJ
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================================
# 3. LOAD AND PROCESS GOEMOTIONS
# =========================================================

print("\n" + "=" * 60)
print("PROCESSING GOEMOTIONS")
print("=" * 60)

go_files = [
    "goemotions_1.csv",
    "goemotions_2.csv",
    "goemotions_3.csv"
]

# Original GoEmotions emotion columns
GO_LABELS = [
    "anger",
    "fear",
    "joy",
    "sadness",
    "disgust",
    "surprise"
]

go_frames = []

for file in go_files:

    path = os.path.join(GOEMOTIONS_DIR, file)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"GoEmotions file not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "id",
        "text",
        "example_very_unclear"
    ] + GO_LABELS

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file}: "
            f"{missing_columns}"
        )

    print(f"\nFile: {file}")
    print("Original rows:", len(df))

    # Remove unclear examples
    unclear = (
        df["example_very_unclear"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1"])
    )

    df = df.loc[~unclear].copy()

    print("Removed unclear rows:", unclear.sum())
    print("Remaining rows:", len(df))

    # Keep required columns
    df = df[
        ["id", "text"] + GO_LABELS
    ].copy()

    df = df.dropna(
        subset=["id", "text"]
    )

    # Convert emotion values to numeric
    for col in GO_LABELS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    go_frames.append(df)


# Combine all three CSV files
go_raw = pd.concat(
    go_frames,
    ignore_index=True
)

print("\nTotal GoEmotions annotation rows:")
print(len(go_raw))


# =========================================================
# 4. AGGREGATE GOEMOTIONS ANNOTATIONS
# =========================================================

print("\nAggregating GoEmotions votes...")

# Map joy to happiness
go_raw = go_raw.rename(
    columns={"joy": "happiness"}
)

# Aggregate annotator votes for each example
go_votes = (
    go_raw
    .groupby(
        ["id", "text"],
        as_index=False
    )[EMOTIONS]
    .sum()
)

print("\nGOEMOTIONS VOTE ANALYSIS")

for emotion in EMOTIONS:

    count_1 = (
        go_votes[emotion] >= 1
    ).sum()

    count_2 = (
        go_votes[emotion] >= 2
    ).sum()

    count_3 = (
        go_votes[emotion] >= 3
    ).sum()

    print(
        f"{emotion:12} | "
        f">=1 vote: {count_1:6} | "
        f">=2 votes: {count_2:6} | "
        f">=3 votes: {count_3:6}"
    )


# Convert votes into binary labels
for emotion in EMOTIONS:

    go_votes[emotion] = (
        go_votes[emotion]
        >= GOEMOTIONS_THRESHOLD
    ).astype(int)


# Add metadata
go = go_votes[
    ["text"] + EMOTIONS
].copy()

go["language"] = "en"
go["source"] = "GoEmotions"

go = go[
    ["text", "language", "source"] + EMOTIONS
]

print("\nGoEmotions unique examples:", len(go))

print(
    "GoEmotions with selected emotions:",
    (go[EMOTIONS].sum(axis=1) > 0).sum()
)

print(
    "GoEmotions with zero selected labels:",
    (go[EMOTIONS].sum(axis=1) == 0).sum()
)


# =========================================================
# 5. LOAD AND PROCESS ARMANEMO
# =========================================================

print("\n" + "=" * 60)
print("PROCESSING ARMANEMO")
print("=" * 60)

arman_files = [
    "train.tsv",
    "test.tsv"
]

arman_frames = []

for file in arman_files:

    path = os.path.join(
        ARMANEMO_DIR,
        file
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ArmanEmo file not found: {path}"
        )

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["text", "label"]
    )

    print(f"\nFile: {file}")
    print("Rows:", len(df))

    arman_frames.append(df)


arman = pd.concat(
    arman_frames,
    ignore_index=True
)

arman = arman.dropna(
    subset=["text", "label"]
).copy()


# Normalize original labels
arman["label"] = (
    arman["label"]
    .astype(str)
    .str.strip()
    .str.upper()
)


print("\nOriginal ArmanEmo labels:")
print(arman["label"].value_counts())


# Label mapping
ARMAN_MAPPING = {
    "ANGRY": "anger",
    "FEAR": "fear",
    "HAPPY": "happiness",
    "SAD": "sadness",
    "HATE": "disgust",
    "SURPRISE": "surprise"
}


# Validate labels
unknown_labels = (
    set(arman["label"].unique())
    - set(ARMAN_MAPPING.keys())
    - {"OTHER"}
)

if unknown_labels:

    raise ValueError(
        f"Unknown ArmanEmo labels: {unknown_labels}"
    )


# Initialize all emotion labels with zero
for emotion in EMOTIONS:

    arman[emotion] = 0


# Convert original labels to standard labels
for original_label, standard_label in ARMAN_MAPPING.items():

    arman.loc[
        arman["label"] == original_label,
        standard_label
    ] = 1


# Add metadata
arman["language"] = "fa"
arman["source"] = "ArmanEmo"

arman = arman[
    ["text", "language", "source"] + EMOTIONS
]

print("\nArmanEmo processed rows:", len(arman))

print(
    "ArmanEmo zero-label samples:",
    (arman[EMOTIONS].sum(axis=1) == 0).sum()
)


# =========================================================
# 6. LOAD AND PROCESS EMOPARS
# =========================================================

print("\n" + "=" * 60)
print("PROCESSING EMOPARS")
print("=" * 60)

emopars_path = os.path.join(
    EMOPARS_DIR,
    "dataset.csv"
)

if not os.path.exists(emopars_path):

    raise FileNotFoundError(
        f"EmoPars file not found: {emopars_path}"
    )


emopars = pd.read_csv(emopars_path)

print("Original shape:", emopars.shape)

# Original EmoPars columns and mapping
EMOPARS_MAPPING = {
    "Anger": "anger",
    "Fear": "fear",
    "Happiness": "happiness",
    "Sadness": "sadness",
    "Hatred": "disgust",
    "Wonder": "surprise"
}


required_columns = [
    "text"
] + list(EMOPARS_MAPPING.keys())


missing_columns = (
    set(required_columns) - set(emopars.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing EmoPars columns: {missing_columns}"
    )


emopars = emopars[
    required_columns
].copy()

emopars = emopars.dropna(
    subset=["text"]
)


# Convert scores to numeric
for original_label in EMOPARS_MAPPING:

    emopars[original_label] = pd.to_numeric(
        emopars[original_label],
        errors="coerce"
    )

    if emopars[original_label].isna().any():

        raise ValueError(
            f"Invalid values in {original_label}"
        )

    if not emopars[original_label].between(0, 5).all():

        raise ValueError(
            f"Values outside 0-5 in {original_label}"
        )


# Convert votes to binary labels
for original_label, standard_label in EMOPARS_MAPPING.items():

    emopars[standard_label] = (
        emopars[original_label]
        >= EMOPARS_THRESHOLD
    ).astype(int)


# Add metadata
emopars["language"] = "fa"
emopars["source"] = "EmoPars"

emopars = emopars[
    ["text", "language", "source"] + EMOTIONS
]

print("\nEmoPars processed rows:", len(emopars))

print(
    "EmoPars zero-label samples:",
    (emopars[EMOTIONS].sum(axis=1) == 0).sum()
)


# =========================================================
# 7. MERGE ALL DATASETS
# =========================================================

print("\n" + "=" * 60)
print("MERGING DATASETS")
print("=" * 60)

all_data = pd.concat(
    [
        go,
        arman,
        emopars
    ],
    ignore_index=True
)

# Normalize text
all_data["text"] = (
    all_data["text"]
    .apply(normalize_text)
)

# Remove empty texts
all_data = all_data[
    all_data["text"].str.len() > 0
].copy()

# Ensure labels are binary
for emotion in EMOTIONS:

    all_data[emotion] = (
        pd.to_numeric(
            all_data[emotion],
            errors="raise"
        )
        .astype(int)
    )

    if not all_data[emotion].isin([0, 1]).all():

        raise ValueError(
            f"Non-binary values detected in {emotion}"
        )


print(
    "Total before deduplication:",
    len(all_data)
)


# =========================================================
# 8. REMOVE DUPLICATES
# =========================================================

print("\nRemoving duplicate texts...")

# Case-insensitive key for duplicate detection
all_data["normalized_text"] = (
    all_data["text"].str.casefold()
)

# Group by language and normalized text.
# Combine positive labels using maximum (OR).
# Preserve all original sources.

final_dataset = (
    all_data
    .groupby(
        ["language", "normalized_text"],
        as_index=False,
        sort=False
    )
    .agg({
        "text": "first",
        "source": lambda x: "|".join(
            sorted(set(x))
        ),
        **{
            emotion: "max"
            for emotion in EMOTIONS
        }
    })
)

final_dataset = final_dataset.drop(
    columns=["normalized_text"]
)

print(
    "Total after deduplication:",
    len(final_dataset)
)


# =========================================================
# 9. VALIDATE FINAL DATASET
# =========================================================

print("\nValidating final dataset...")

final_columns = [
    "text",
    "language",
    "source"
] + EMOTIONS

final_dataset = final_dataset[
    final_columns
].copy()


# Check missing values
if final_dataset.isnull().any().any():

    raise ValueError(
        "Missing values detected in final dataset!"
    )


# Check duplicate texts
duplicate_count = final_dataset.duplicated(
    subset=["language", "text"]
).sum()

if duplicate_count > 0:

    raise ValueError(
        f"Duplicate texts remain: {duplicate_count}"
    )


# Check binary labels
for emotion in EMOTIONS:

    if not final_dataset[emotion].isin([0, 1]).all():

        raise ValueError(
            f"Invalid labels in {emotion}"
        )


# Calculate active emotions
final_dataset["active_emotions"] = (
    final_dataset[EMOTIONS].sum(axis=1)
)


# Shuffle dataset
final_dataset = final_dataset.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


# Remove temporary column from final CSV
final_dataset_to_save = final_dataset.drop(
    columns=["active_emotions"]
)


# =========================================================
# 10. SAVE FINAL DATASET
# =========================================================

final_dataset_to_save.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 11. FINAL REPORT
# =========================================================

print("\n" + "=" * 60)
print("DATASET MERGE COMPLETED SUCCESSFULLY")
print("=" * 60)


print("\nFinal shape:")
print(final_dataset_to_save.shape)


print("\nSource distribution:")
print(
    final_dataset_to_save["source"].value_counts()
)


print("\nLanguage distribution:")
print(
    final_dataset_to_save["language"].value_counts()
)


print("\nEmotion distribution:")

for emotion in EMOTIONS:

    positive = (
        final_dataset_to_save[emotion].sum()
    )

    negative = (
        len(final_dataset_to_save) - positive
    )

    percentage = (
        positive / len(final_dataset_to_save) * 100
    )

    print(
        f"{emotion:12} | "
        f"Positive: {positive:7} | "
        f"Negative: {negative:7} | "
        f"Positive %: {percentage:.2f}%"
    )


print("\nMulti-label distribution:")

print(
    final_dataset["active_emotions"]
    .value_counts()
    .sort_index()
)


print("\nZero-label samples by source:")

zero_label_data = final_dataset[
    final_dataset["active_emotions"] == 0
]

print(
    zero_label_data["source"].value_counts()
)


print("\nMissing values:")

print(
    final_dataset_to_save.isnull().sum()
)


print("\nDuplicate texts remaining:")

print(
    final_dataset_to_save.duplicated(
        subset=["language", "text"]
    ).sum()
)


print("\nOutput file:")
print(OUTPUT_FILE)


print("\n" + "=" * 60)
print("ALL OPERATIONS FINISHED")
print("=" * 60)

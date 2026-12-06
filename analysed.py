
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import re
import unicodedata

from pathlib import Path
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT / "datasets" / "processed" /
    "unified_emotion_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "eda"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EMOTIONS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

RANDOM_STATE = 42

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)
pd.set_option("display.max_colwidth", 150)


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATASET")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(
    DATA_PATH,
    encoding="utf-8-sig"
)

print("Dataset path:", DATA_PATH)
print("Dataset shape:", df.shape)

required_columns = [
    "text",
    "language",
    "source",
    "original_split"
] + EMOTIONS

missing_columns = (
    set(required_columns) - set(df.columns)
)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df["text"] = df["text"].fillna("").astype(str)

df["active_emotions"] = df[EMOTIONS].sum(axis=1)


# ============================================================
# 1. GENERAL DATASET OVERVIEW
# ============================================================

print("\n" + "=" * 70)
print("1. GENERAL DATASET OVERVIEW")
print("=" * 70)

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nDuplicate texts:")
print(
    df.duplicated(
        subset=["language", "text"]
    ).sum()
)

print("\nMemory usage (MB):")
print(
    round(
        df.memory_usage(deep=True).sum() / (1024 ** 2),
        2
    )
)


# ============================================================
# 2. SOURCE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("2. SOURCE DISTRIBUTION")
print("=" * 70)

print("\nSource distribution:")
print(df["source"].value_counts())

print("\nSource percentage:")
print(
    (df["source"].value_counts(normalize=True) * 100)
    .round(2)
)

source_counts = df["source"].value_counts()

plt.figure(figsize=(9, 5))

plt.bar(
    source_counts.index,
    source_counts.values
)

plt.title("Dataset Distribution by Source")
plt.xlabel("Source")
plt.ylabel("Number of Samples")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_source_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 3. ORIGINAL SPLIT DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("3. ORIGINAL SPLIT DISTRIBUTION")
print("=" * 70)

print(df["original_split"].value_counts())

print("\nSplit distribution by source:")

print(
    pd.crosstab(
        df["source"],
        df["original_split"]
    )
)


# ============================================================
# 4. EMOTION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("4. EMOTION DISTRIBUTION")
print("=" * 70)

emotion_results = []

for emotion in EMOTIONS:

    positive = int(df[emotion].sum())

    negative = len(df) - positive

    positive_percentage = (
        positive / len(df)
    ) * 100

    emotion_results.append({
        "emotion": emotion,
        "positive": positive,
        "negative": negative,
        "positive_percentage": positive_percentage
    })


emotion_df = pd.DataFrame(emotion_results)

print(
    emotion_df.to_string(
        index=False,
        formatters={
            "positive_percentage": "{:.2f}%".format
        }
    )
)

emotion_df.to_csv(
    OUTPUT_DIR / "emotion_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)


# Emotion distribution chart

plt.figure(figsize=(10, 6))

plt.bar(
    emotion_df["emotion"],
    emotion_df["positive"]
)

plt.title("Positive Samples per Emotion")
plt.xlabel("Emotion")
plt.ylabel("Number of Positive Samples")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_emotion_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 5. LABEL IMBALANCE
# ============================================================

print("\n" + "=" * 70)
print("5. LABEL IMBALANCE ANALYSIS")
print("=" * 70)

for _, row in emotion_df.iterrows():

    ratio = (
        row["negative"] / row["positive"]
        if row["positive"] > 0 else np.inf
    )

    print(
        f"{row['emotion']:12} | "
        f"Positive/Negative ratio: "
        f"1:{ratio:.2f}"
    )


# ============================================================
# 6. ZERO-LABEL ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("6. ZERO-LABEL ANALYSIS")
print("=" * 70)

zero_label_df = df[
    df["active_emotions"] == 0
].copy()

positive_label_df = df[
    df["active_emotions"] > 0
].copy()

zero_count = len(zero_label_df)

positive_count = len(positive_label_df)

print("Total samples:", len(df))

print(
    "Zero-label samples:",
    zero_count,
    f"({zero_count / len(df) * 100:.2f}%)"
)

print(
    "Samples with at least one emotion:",
    positive_count,
    f"({positive_count / len(df) * 100:.2f}%)"
)

print("\nZero-label samples by source:")

print(
    zero_label_df["source"].value_counts()
)

print("\nZero-label samples by original split:")

print(
    zero_label_df["original_split"].value_counts()
)


# Zero-label by source chart

zero_by_source = (
    zero_label_df["source"].value_counts()
)

plt.figure(figsize=(9, 5))

plt.bar(
    zero_by_source.index,
    zero_by_source.values
)

plt.title("Zero-label Samples by Source")
plt.xlabel("Source")
plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_zero_label_by_source.png",
    dpi=300
)

plt.close()


# ============================================================
# 7. MULTI-LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("7. MULTI-LABEL DISTRIBUTION")
print("=" * 70)

multi_label_distribution = (
    df["active_emotions"]
    .value_counts()
    .sort_index()
)

print(multi_label_distribution)

multi_label_distribution.to_csv(
    OUTPUT_DIR / "multi_label_distribution.csv",
    encoding="utf-8-sig"
)


plt.figure(figsize=(9, 5))

plt.bar(
    multi_label_distribution.index.astype(str),
    multi_label_distribution.values
)

plt.title("Number of Active Emotions per Sample")
plt.xlabel("Number of Emotions")
plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_multi_label_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 8. LABEL CO-OCCURRENCE
# ============================================================

print("\n" + "=" * 70)
print("8. LABEL CO-OCCURRENCE")
print("=" * 70)

co_occurrence = (
    df[EMOTIONS].T @ df[EMOTIONS]
)

print("\nEmotion co-occurrence matrix:")
print(co_occurrence)

co_occurrence.to_csv(
    OUTPUT_DIR / "label_co_occurrence.csv",
    encoding="utf-8-sig"
)


plt.figure(figsize=(8, 7))

plt.imshow(
    co_occurrence.values,
    interpolation="nearest",
    aspect="auto"
)

plt.colorbar(label="Co-occurrence Count")

plt.xticks(
    range(len(EMOTIONS)),
    EMOTIONS,
    rotation=35
)

plt.yticks(
    range(len(EMOTIONS)),
    EMOTIONS
)

plt.title("Emotion Label Co-occurrence")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_label_co_occurrence.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. TEXT LENGTH ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("9. TEXT LENGTH ANALYSIS")
print("=" * 70)


df["char_count"] = df["text"].str.len()

df["word_count"] = (
    df["text"]
    .str.split()
    .str.len()
)

print("\nCharacter count statistics:")
print(df["char_count"].describe())

print("\nWord count statistics:")
print(df["word_count"].describe())


print("\nText length by source:")

print(
    df.groupby("source")[
        ["char_count", "word_count"]
    ].describe().round(2)
)


print("\nText length by label status:")

df["label_status"] = np.where(
    df["active_emotions"] == 0,
    "Zero-label",
    "Has-emotion"
)

print(
    df.groupby("label_status")[
        ["char_count", "word_count"]
    ].describe().round(2)
)


# Character length histogram

plt.figure(figsize=(10, 6))

plt.hist(
    df["char_count"],
    bins=50
)

plt.title("Text Character Length Distribution")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_character_length_distribution.png",
    dpi=300
)

plt.close()


# Word length histogram

plt.figure(figsize=(10, 6))

plt.hist(
    df["word_count"],
    bins=50
)

plt.title("Text Word Count Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_word_length_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 10. EXTREME TEXT LENGTHS
# ============================================================

print("\n" + "=" * 70)
print("10. EXTREME TEXT LENGTHS")
print("=" * 70)

print("\nShortest texts:")

print(
    df.nsmallest(
        15,
        "word_count"
    )[["text", "word_count", "source"]].to_string(index=False)
)

print("\nLongest texts:")

print(
    df.nlargest(
        15,
        "word_count"
    )[["text", "word_count", "source"]].to_string(index=False)
)


# ============================================================
# 11. PERSIAN TEXT QUALITY
# ============================================================

print("\n" + "=" * 70)
print("11. PERSIAN TEXT QUALITY")
print("=" * 70)


def count_pattern(series, pattern):

    total = 0

    for text in series:

        if pd.isna(text):
            continue

        total += len(
            re.findall(pattern, str(text))
        )

    return total


text_series = df["text"]


# Persian / Arabic characters

persian_chars = count_pattern(
    text_series,
    r"[\u0600-\u06FF]"
)

persian_specific_chars = count_pattern(
    text_series,
    r"[پچژگکی]"
)

arabic_specific_chars = count_pattern(
    text_series,
    r"[يىك]"
)

latin_chars = count_pattern(
    text_series,
    r"[a-zA-Z]"
)

digits = count_pattern(
    text_series,
    r"[0-9۰-۹٠-٩]"
)

zwnj_count = count_pattern(
    text_series,
    "\u200c"
)

url_count = count_pattern(
    text_series,
    r"https?://|www\."
)

email_count = count_pattern(
    text_series,
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


print("Persian/Arabic characters:", persian_chars)
print("Persian-specific characters:", persian_specific_chars)
print("Arabic-specific characters:", arabic_specific_chars)
print("Latin characters:", latin_chars)
print("Digits:", digits)
print("ZWNJ characters:", zwnj_count)
print("Texts containing URLs:", url_count)
print("Texts containing emails:", email_count)


# ============================================================
# 12. TEXT QUALITY FLAGS
# ============================================================

print("\n" + "=" * 70)
print("12. TEXT QUALITY FLAGS")
print("=" * 70)


df["has_latin"] = df["text"].apply(
    lambda x: bool(re.search(r"[a-zA-Z]", str(x)))
)

df["has_url"] = df["text"].apply(
    lambda x: bool(re.search(r"https?://|www\.", str(x)))
)

df["has_digits"] = df["text"].apply(
    lambda x: bool(re.search(r"[0-9۰-۹٠-٩]", str(x)))
)

df["has_repeated_chars"] = df["text"].apply(
    lambda x: bool(re.search(r"(.)\1{3,}", str(x)))
)

df["has_persian_chars"] = df["text"].apply(
    lambda x: bool(re.search(r"[\u0600-\u06FF]", str(x)))
)

quality_columns = [
    "has_latin",
    "has_url",
    "has_digits",
    "has_repeated_chars",
    "has_persian_chars"
]

print("\nQuality flag counts:")

for column in quality_columns:

    count = int(df[column].sum())

    percentage = count / len(df) * 100

    print(
        f"{column:25} | "
        f"{count:7} | "
        f"{percentage:.2f}%"
    )


# ============================================================
# 13. NORMALIZATION COLLISION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("13. NORMALIZATION COLLISION ANALYSIS")
print("=" * 70)


def diagnostic_normalize(text):

    text = unicodedata.normalize("NFC", str(text))

    # Normalize Arabic Yeh/Kaf for comparison only
    text = text.replace("ي", "ی")
    text = text.replace("ى", "ی")
    text = text.replace("ك", "ک")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["comparison_text"] = df["text"].apply(
    diagnostic_normalize
)

collision_groups = (
    df.groupby("comparison_text")
    .filter(lambda x: len(x) > 1)
)

print(
    "Potential duplicate groups after diagnostic normalization:",
    collision_groups["comparison_text"].nunique()
)

print(
    "Rows involved in potential duplicates:",
    len(collision_groups)
)

if not collision_groups.empty:

    print("\nExamples of potential duplicates:")

    print(
        collision_groups[
            ["text", "source", "comparison_text"]
        ].head(20).to_string(index=False)
    )


# ============================================================
# 14. LABEL DISTRIBUTION BY SOURCE
# ============================================================

print("\n" + "=" * 70)
print("14. LABEL DISTRIBUTION BY SOURCE")
print("=" * 70)


source_label_distribution = (
    df.groupby("source")[EMOTIONS]
    .agg(["sum", "count"])
)

print(source_label_distribution)

source_label_distribution.to_csv(
    OUTPUT_DIR / "source_label_distribution.csv",
    encoding="utf-8-sig"
)


# Also show positive percentages by source

for source in df["source"].unique():

    subset = df[df["source"] == source]

    print(f"\nSource: {source}")
    print("Samples:", len(subset))

    for emotion in EMOTIONS:

        positive = int(subset[emotion].sum())

        percentage = positive / len(subset) * 100

        print(
            f"{emotion:12} | "
            f"{positive:6} | "
            f"{percentage:.2f}%"
        )


# ============================================================
# 15. ZERO-LABEL SAMPLE INSPECTION
# ============================================================

print("\n" + "=" * 70)
print("15. ZERO-LABEL SAMPLE INSPECTION")
print("=" * 70)


for source in df["source"].unique():

    source_zero = zero_label_df[
        zero_label_df["source"] == source
    ]

    print(f"\nSOURCE: {source}")

    if len(source_zero) == 0:
        print("No zero-label samples.")
        continue

    sample_size = min(15, len(source_zero))

    sample = source_zero.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    for index, row in sample.iterrows():

        print(
            f"\n[{index}] "
            f"Split: {row['original_split']}"
        )

        print(row["text"])


# ============================================================
# 16. POSITIVE SAMPLE INSPECTION
# ============================================================

print("\n" + "=" * 70)
print("16. POSITIVE SAMPLE INSPECTION")
print("=" * 70)


for emotion in EMOTIONS:

    emotion_samples = df[
        df[emotion] == 1
    ]

    print(f"\nEMOTION: {emotion}")

    sample_size = min(
        5,
        len(emotion_samples)
    )

    if sample_size == 0:
        continue

    sample = emotion_samples.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    for _, row in sample.iterrows():

        active = [
            e for e in EMOTIONS
            if row[e] == 1
        ]

        print("\nText:", row["text"])
        print("Source:", row["source"])
        print("Active emotions:", active)


# ============================================================
# 17. SAVE TEXT STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("17. SAVING REPORTS")
print("=" * 70)


text_statistics = pd.DataFrame({
    "metric": [
        "total_samples",
        "total_zero_label",
        "total_positive_label",
        "average_char_count",
        "median_char_count",
        "average_word_count",
        "median_word_count",
        "maximum_word_count",
        "minimum_word_count",
        "texts_with_latin",
        "texts_with_urls",
        "texts_with_digits",
        "texts_with_repeated_chars",
        "texts_with_persian_chars"
    ],
    "value": [
        len(df),
        zero_count,
        positive_count,
        df["char_count"].mean(),
        df["char_count"].median(),
        df["word_count"].mean(),
        df["word_count"].median(),
        df["word_count"].max(),
        df["word_count"].min(),
        int(df["has_latin"].sum()),
        int(df["has_url"].sum()),
        int(df["has_digits"].sum()),
        int(df["has_repeated_chars"].sum()),
        int(df["has_persian_chars"].sum())
    ]
})

text_statistics.to_csv(
    OUTPUT_DIR / "text_statistics.csv",
    index=False,
    encoding="utf-8-sig"
)


# Save a sample of zero-label data for manual review

zero_label_df.sample(
    n=min(500, len(zero_label_df)),
    random_state=RANDOM_STATE
).to_csv(
    OUTPUT_DIR / "zero_label_samples.csv",
    index=False,
    encoding="utf-8-sig"
)


# Save a sample of positive data

positive_label_df.sample(
    n=min(500, len(positive_label_df)),
    random_state=RANDOM_STATE
).to_csv(
    OUTPUT_DIR / "positive_label_samples.csv",
    index=False,
    encoding="utf-8-sig"
)


# Save all text quality flags

df[
    [
        "text",
        "source",
        "original_split",
        "char_count",
        "word_count"
    ] + quality_columns
].to_csv(
    OUTPUT_DIR / "text_quality_report.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nTotal samples:", len(df))

print("Total emotions:", len(EMOTIONS))

print("Total zero-label samples:", zero_count)

print("Total positive-label samples:", positive_count)

print("\nEDA output directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    print(file.name)

print("\nAll EDA analyses completed.")

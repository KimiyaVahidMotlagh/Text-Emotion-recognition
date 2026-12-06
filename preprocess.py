
import pandas as pd
import re
import unicodedata

from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


INPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "unified_emotion_dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "preprocessed_classical_dataset.csv"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TEXT_COLUMN = "text"

LABEL_COLUMNS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

REQUIRED_COLUMNS = [
    TEXT_COLUMN,
    *LABEL_COLUMNS
]


# ============================================================
# 3. PERSIAN CHARACTER NORMALIZATION
# ============================================================

def normalize_persian_characters(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Arabic to Persian characters
    character_mapping = {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه"
    }

    for old, new in character_mapping.items():
        text = text.replace(old, new)

    # Remove Tatweel
    text = text.replace("ـ", "")

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text
    )

    # Persian and Arabic digits to English digits
    digit_mapping = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
        "01234567890123456789"
    )

    text = text.translate(digit_mapping)

    return text


# ============================================================
# 4. GENERAL TEXT CLEANING
# ============================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Normalize Persian characters
    text = normalize_persian_characters(text)

    # Convert English characters to lowercase
    text = text.lower()

    # Replace URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URL ",
        text
    )

    # Replace email addresses
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        " EMAIL ",
        text
    )

    # Remove HTML tags
    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    # Remove control characters while preserving ZWNJ
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc"
        or char == "\u200c"
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 5. LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_csv(
    INPUT_PATH,
    encoding="utf-8"
)

print("Original shape:", df.shape)
print("Columns:", df.columns.tolist())


# ============================================================
# 6. VALIDATE COLUMNS
# ============================================================

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 7. TEXT PREPROCESSING
# ============================================================

print("\n" + "=" * 60)
print("PREPROCESSING TEXT")
print("=" * 60)

df["text_classical"] = df[TEXT_COLUMN].apply(clean_text)

print("Text preprocessing completed.")


# ============================================================
# 8. EMPTY TEXT CHECK
# ============================================================

empty_text_count = (
    df["text_classical"]
    .str.strip()
    .eq("")
    .sum()
)

print("\nEmpty texts:", empty_text_count)


# ============================================================
# 9. LABEL VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("LABEL DISTRIBUTION")
print("=" * 60)

for label in LABEL_COLUMNS:

    df[label] = pd.to_numeric(
        df[label],
        errors="raise"
    )

    if not df[label].isin([0, 1]).all():
        raise ValueError(
            f"Label {label} contains values other than 0 and 1."
        )

    print(
        f"{label}: "
        f"{int(df[label].sum())} positive samples"
    )


# ============================================================
# 10. SAVE DATASET
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("PREPROCESSING FINISHED")
print("=" * 60)

print("Final shape:", df.shape)
print("Output:", OUTPUT_PATH)


# ============================================================
# 11. SAMPLE COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("SAMPLE TEXTS")
print("=" * 60)

sample = df.sample(
    n=min(10, len(df)),
    random_state=42
)

for index, row in sample.iterrows():

    print("\n" + "-" * 60)

    print("Original:")
    print(row["text"])

    print("\nPreprocessed:")
    print(row["text_classical"])

print("\nDone!")

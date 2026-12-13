# ============================================================
# PERSIAN TEXT PREPROCESSING
# Project: Text-Based Emotion Recognition
# Models: XGBoost, Linear SVM, Random Forest
# ============================================================

import re
import html
import unicodedata
import pandas as pd

from pathlib import Path


# ============================================================
# 1. PATHS AND CONFIGURATION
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

TEXT_COLUMN = "text"
OUTPUT_TEXT_COLUMN = "text_classical"

LABEL_COLUMNS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

RANDOM_STATE = 42


# ============================================================
# 2. EMOJI MAPPING
# ============================================================

EMOJI_MAPPING = {
    # Happiness / laughter
    "😀": " EMOJI_HAPPY ",
    "😃": " EMOJI_HAPPY ",
    "😄": " EMOJI_HAPPY ",
    "😁": " EMOJI_HAPPY ",
    "😆": " EMOJI_LAUGH ",
    "😂": " EMOJI_LAUGH ",
    "🤣": " EMOJI_LAUGH ",
    "😊": " EMOJI_HAPPY ",
    "😇": " EMOJI_HAPPY ",
    "🙂": " EMOJI_HAPPY ",
    "🙃": " EMOJI_HAPPY ",
    "😉": " EMOJI_WINK ",
    "😍": " EMOJI_LOVE ",
    "🥰": " EMOJI_LOVE ",
    "😘": " EMOJI_LOVE ",
    "😗": " EMOJI_LOVE ",
    "😙": " EMOJI_LOVE ",
    "😚": " EMOJI_LOVE ",
    "❤️": " EMOJI_HEART ",
    "❤": " EMOJI_HEART ",
    "💚": " EMOJI_HEART ",
    "💙": " EMOJI_HEART ",
    "💕": " EMOJI_HEART ",
    "💖": " EMOJI_HEART ",
    "💗": " EMOJI_HEART ",
    "💓": " EMOJI_HEART ",
    "💞": " EMOJI_HEART ",
    "💘": " EMOJI_HEART ",
    "💝": " EMOJI_HEART ",

    # Sadness
    "😢": " EMOJI_SAD ",
    "😭": " EMOJI_CRY ",
    "😥": " EMOJI_SAD ",
    "😓": " EMOJI_SAD ",
    "😔": " EMOJI_SAD ",
    "😞": " EMOJI_SAD ",
    "😟": " EMOJI_SAD ",
    "🙁": " EMOJI_SAD ",
    "☹️": " EMOJI_SAD ",
    "☹": " EMOJI_SAD ",

    # Anger
    "😠": " EMOJI_ANGRY ",
    "😡": " EMOJI_ANGRY ",
    "🤬": " EMOJI_ANGRY ",
    "👿": " EMOJI_ANGRY ",
    "💢": " EMOJI_ANGRY ",

    # Fear / surprise
    "😨": " EMOJI_FEAR ",
    "😰": " EMOJI_FEAR ",
    "😱": " EMOJI_FEAR ",
    "😧": " EMOJI_FEAR ",
    "😦": " EMOJI_FEAR ",
    "😳": " EMOJI_SURPRISED ",
    "😲": " EMOJI_SURPRISED ",
    "😮": " EMOJI_SURPRISED ",
    "😯": " EMOJI_SURPRISED ",

    # Disgust / contempt
    "🤢": " EMOJI_DISGUST ",
    "🤮": " EMOJI_DISGUST ",
    "😒": " EMOJI_DISAPPROVAL ",
    "🙄": " EMOJI_EYE_ROLL ",

    # Other expressions
    "🤔": " EMOJI_THINKING ",
    "🤫": " EMOJI_SILENT ",
    "🤐": " EMOJI_SILENT ",
    "👏": " EMOJI_CLAP ",
    "👍": " EMOJI_THUMBS_UP ",
    "👎": " EMOJI_THUMBS_DOWN ",
    "🙏": " EMOJI_PRAY ",
    "💔": " EMOJI_BROKEN_HEART ",
    "🔥": " EMOJI_FIRE ",
    "💀": " EMOJI_SKULL ",
    "✨": " EMOJI_SPARKLES ",
    "🎉": " EMOJI_CELEBRATION ",
    "🥳": " EMOJI_CELEBRATION ",
}


# ============================================================
# 3. EMOTICON MAPPING
# ============================================================

EMOTICON_PATTERNS = [
    # Laughter
    (r":-?D+", " EMOTICON_LAUGH "),
    (r"=D+", " EMOTICON_LAUGH "),
    (r"X-D+", " EMOTICON_LAUGH "),
    (r";-?D+", " EMOTICON_LAUGH "),

    # Smiling
    (r":-?\)+", " EMOTICON_HAPPY "),
    (r"=\)+", " EMOTICON_HAPPY "),
    (r";-?\)+", " EMOTICON_WINK "),
    (r"\^_\^+", " EMOTICON_HAPPY "),
    (r"\^-\^+", " EMOTICON_HAPPY "),

    # Sadness
    (r":-?\(+", " EMOTICON_SAD "),
    (r"=\(+", " EMOTICON_SAD "),
    (r":'-?\(+", " EMOTICON_CRY "),

    # Anger
    (r">:-?\(+", " EMOTICON_ANGRY "),
    (r">:\(+", " EMOTICON_ANGRY "),

    # Other
    (r":-?\/+", " EMOTICON_UNSURE "),
    (r":-?\\+", " EMOTICON_UNSURE "),
    (r"<3+", " EMOTICON_HEART "),
    (r"-_-+", " EMOTICON_UNAMUSED "),
    (r"\._\.+", " EMOTICON_UNAMUSED "),
]

COMPILED_EMOTICON_PATTERNS = [
    (re.compile(pattern, flags=re.IGNORECASE), replacement)
    for pattern, replacement in EMOTICON_PATTERNS
]


# ============================================================
# 4. APOSTROPHE NORMALIZATION
# ============================================================

def normalize_apostrophes(text):

    apostrophe_variants = [
        "’", "‘", "ʼ", "＇", "`", "´", "ʹ"
    ]

    for char in apostrophe_variants:
        text = text.replace(char, "'")

    return text


# ============================================================
# 5. PERSIAN CHARACTER NORMALIZATION
# ============================================================

def normalize_persian_characters(text):

    text = unicodedata.normalize("NFC", text)

    character_mapping = {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "ٱ": "ا",
    }

    for original, normalized in character_mapping.items():
        text = text.replace(original, normalized)

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670]",
        "",
        text
    )

    # Remove tatweel
    text = text.replace("ـ", "")

    # Persian and Arabic digits -> English digits
    digit_mapping = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
        "01234567890123456789"
    )

    text = text.translate(digit_mapping)

    return text


# ============================================================
# 6. ENGLISH CONTRACTION NORMALIZATION
# ============================================================

CONTRACTIONS = {
    "can't": "cannot",
    "cannot": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "needn't": "need not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what's": "what is",
    "who's": "who is",
    "i've": "i have",
    "you've": "you have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "you'll": "you will",
    "we'll": "we will",
    "they'll": "they will",
    "i'd": "i would",
    "you'd": "you would",
    "we'd": "we would",
    "they'd": "they would",
}

CONTRACTION_PATTERN = re.compile(
    r"\b(" + "|".join(
        re.escape(key)
        for key in sorted(CONTRACTIONS, key=len, reverse=True)
    ) + r")\b",
    flags=re.IGNORECASE
)


def normalize_contractions(text):

    def replace_contraction(match):
        contraction = match.group(0).lower()
        return CONTRACTIONS[contraction]

    return CONTRACTION_PATTERN.sub(
        replace_contraction,
        text
    )


# ============================================================
# 7. URL AND EMAIL NORMALIZATION
# ============================================================

def normalize_links(text):

    # Email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        " EMAIL ",
        text
    )

    # URLs
    text = re.sub(
        r"(https?://\S+|www\.\S+)",
        " URL ",
        text,
        flags=re.IGNORECASE
    )

    return text


# ============================================================
# 8. EMOTICON NORMALIZATION
# ============================================================

def normalize_emoticons(text):

    for pattern, replacement in COMPILED_EMOTICON_PATTERNS:
        text = pattern.sub(replacement, text)

    return text


# ============================================================
# 9. EMOJI NORMALIZATION
# ============================================================

def normalize_emojis(text):

    # Longest emoji sequences first
    sorted_emojis = sorted(
        EMOJI_MAPPING.keys(),
        key=len,
        reverse=True
    )

    for emoji in sorted_emojis:
        text = text.replace(
            emoji,
            EMOJI_MAPPING[emoji]
        )

    return text


# ============================================================
# 10. REPEATED CHARACTER NORMALIZATION
# ============================================================

def normalize_repeated_characters(text):

    # Keep at most two consecutive repetitions.
    # Examples:
    # عااااالی -> عاالی
    # خووووب -> خوب
    # بددددد -> بدد

    text = re.sub(
        r"([^\W\d_])\1{2,}",
        r"\1\1",
        text,
        flags=re.UNICODE
    )

    return text


# ============================================================
# 11. UNUSUAL CHARACTER NORMALIZATION
# ============================================================

def normalize_unusual_characters(text):

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    # Remove zero-width characters and BOM.
    # Preserve Persian ZWNJ (U+200C).
    text = re.sub(
        r"[\u200B\u200D\uFEFF]",
        "",
        text
    )

    # Remove control characters except whitespace
    text = "".join(
        char
        for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\r\t"
    )

    return text


# ============================================================
# 12. PUNCTUATION NORMALIZATION
# ============================================================

def normalize_punctuation(text):

    # Normalize repeated identical punctuation marks.
    # Examples:
    # ؟؟؟ -> ؟
    # !!! -> !
    # ،،، -> ،
    # ... -> .

    text = re.sub(
        r"([!?؟،,؛;:.])\1+",
        r"\1",
        text
    )

    # Remove spaces before punctuation
    text = re.sub(
        r"\s+([،؛؟!,.?:;])",
        r"\1",
        text
    )

    # Ensure one space after punctuation when followed by text.
    # Do not split punctuation sequences or decimal numbers.
    text = re.sub(
        r"([،؛؟!])(?=\S)",
        r"\1 ",
        text
    )

    # Remove accidental spaces between repeated punctuation
    text = re.sub(
        r"([!?؟،,؛;:.])\s+([!?؟،,؛;:.])",
        r"\1\2",
        text
    )

    # Collapse repeated punctuation again after spacing cleanup
    text = re.sub(
        r"([!?؟،,؛;:.])\1+",
        r"\1",
        text
    )

    return text


# ============================================================
# 13. WHITESPACE NORMALIZATION
# ============================================================

def normalize_whitespace(text):

    # Normalize tabs and line breaks
    text = re.sub(
        r"[\r\n\t]+",
        " ",
        text
    )

    # Collapse multiple spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 14. COMPLETE TEXT CLEANING PIPELINE
# ============================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # 1. Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Persian / Arabic characters
    text = normalize_persian_characters(text)

    # 3. Apostrophes
    text = normalize_apostrophes(text)

    # 4. Lowercase English characters
    text = text.lower()

    # 5. English contractions
    text = normalize_contractions(text)

    # 6. URLs and emails
    text = normalize_links(text)

    # 7. Emoticons before punctuation normalization
    text = normalize_emoticons(text)

    # 8. Emojis
    text = normalize_emojis(text)

    # 9. HTML and unusual characters
    text = normalize_unusual_characters(text)

    # 10. Repeated letters
    text = normalize_repeated_characters(text)

    # 11. Punctuation
    text = normalize_punctuation(text)

    # 12. Whitespace
    text = normalize_whitespace(text)

    return text


# ============================================================
# 15. LOAD DATASET
# ============================================================

print("=" * 65)
print("LOADING DATASET")
print("=" * 65)

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input dataset not found:\n{INPUT_PATH}"
    )

df = pd.read_csv(
    INPUT_PATH,
    encoding="utf-8-sig"
)

print(f"Original shape: {df.shape}")
print(f"Columns: {list(df.columns)}")


# ============================================================
# 16. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    TEXT_COLUMN,
    *LABEL_COLUMNS
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 17. TEXT PREPROCESSING
# ============================================================

print("\n" + "=" * 65)
print("TEXT PREPROCESSING")
print("=" * 65)

df[OUTPUT_TEXT_COLUMN] = df[TEXT_COLUMN].apply(clean_text)

print("Text preprocessing completed.")

empty_processed = (
    df[OUTPUT_TEXT_COLUMN]
    .fillna("")
    .str.strip()
    .eq("")
    .sum()
)

print(f"Empty preprocessed texts: {empty_processed}")


# ============================================================
# 18. LABEL VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("LABEL VALIDATION")
print("=" * 65)

for label in LABEL_COLUMNS:

    df[label] = pd.to_numeric(
        df[label],
        errors="coerce"
    )

    if df[label].isna().any():
        raise ValueError(
            f"Label '{label}' contains missing or invalid values."
        )

    if not df[label].isin([0, 1]).all():
        raise ValueError(
            f"Label '{label}' contains values other than 0 and 1."
        )

    print(
        f"{label}: {int(df[label].sum())} positive samples"
    )


# ============================================================
# 19. TEXT QUALITY REPORT
# ============================================================

print("\n" + "=" * 65)
print("TEXT QUALITY REPORT")
print("=" * 65)

original_text = (
    df[TEXT_COLUMN]
    .fillna("")
    .astype(str)
)

processed_text = (
    df[OUTPUT_TEXT_COLUMN]
    .fillna("")
    .astype(str)
)

original_duplicates = original_text.duplicated().sum()

processed_duplicates = processed_text.duplicated().sum()

print(f"Original text count: {len(df)}")

print(
    f"Empty original texts: "
    f"{original_text.str.strip().eq('').sum()}"
)

print(
    f"Empty processed texts: "
    f"{processed_text.str.strip().eq('').sum()}"
)

print(
    f"Original duplicate texts: {original_duplicates}"
)

print(
    f"Processed duplicate texts: {processed_duplicates}"
)

print(
    f"Average original character count: "
    f"{original_text.str.len().mean():.2f}"
)

print(
    f"Average processed character count: "
    f"{processed_text.str.len().mean():.2f}"
)


# ============================================================
# 20. PREPROCESSING EXAMPLES
# ============================================================

print("\n" + "=" * 65)
print("ORIGINAL VS PREPROCESSED TEXT")
print("=" * 65)

sample_size = min(15, len(df))

sample_df = df.sample(
    n=sample_size,
    random_state=RANDOM_STATE
)

for _, row in sample_df.iterrows():

    print("\n" + "-" * 65)

    print("\nOriginal:")
    print(row[TEXT_COLUMN])

    print("\nPreprocessed:")
    print(row[OUTPUT_TEXT_COLUMN])

    print("\nLabels:")

    for label in LABEL_COLUMNS:
        print(f"{label}: {int(row[label])}")


# ============================================================
# 21. SAVE PREPROCESSED DATASET
# ============================================================

print("\n" + "=" * 65)
print("SAVING DATASET")
print("=" * 65)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("Saved successfully!")
print(f"Output: {OUTPUT_PATH}")
print(f"Final shape: {df.shape}")


# ============================================================
# 22. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETED")
print("=" * 65)

print(f"Input rows: {len(df)}")
print(f"Output rows: {len(df)}")

print(
    f"Empty processed texts: "
    f"{df[OUTPUT_TEXT_COLUMN].fillna('').str.strip().eq('').sum()}"
)

print(
    f"Processed duplicate texts: "
    f"{df[OUTPUT_TEXT_COLUMN].duplicated().sum()}"
)

print("\nOutput file:")
print(OUTPUT_PATH)

print("\nNext step:")
print("Run split_dataset.py again.")

print("\nDONE!")
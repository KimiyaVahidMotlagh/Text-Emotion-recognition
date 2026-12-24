import os
import json
import numpy as np
import pandas as pd
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = r"D:\MAFirstTerm\KalanDade"

LABEL_DIR = os.path.join(
    PROJECT_DIR,
    "features",
    "classical",
    "labels"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "reports",
    "label_powerset_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABELS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

SPLITS = [
    "train",
    "validation",
    "test"
]

SUPPORT_THRESHOLDS = [1, 2, 5, 10, 20, 50]

# ============================================================
# LOAD LABELS
# ============================================================

print("=" * 75)
print("LABEL POWERSET FEASIBILITY ANALYSIS")
print("=" * 75)

y_data = {}

for split in SPLITS:

    path = os.path.join(
        LABEL_DIR,
        f"y_{split}.npy"
    )

    y = np.load(path)

    if y.ndim != 2 or y.shape[1] != len(LABELS):
        raise ValueError(
            f"Unexpected shape for {split}: {y.shape}"
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"Labels in {split} are not binary."
        )

    y_data[split] = y.astype(int)

    print(f"{split.upper():12s}: {y.shape}")

# ============================================================
# ENCODE LABEL COMBINATIONS
# ============================================================

def encode_combination(row):

    return "".join(str(int(value)) for value in row)


def decode_combination(code):

    return [
        LABELS[i]
        for i, value in enumerate(code)
        if value == "1"
    ]


def combination_name(code):

    emotions = decode_combination(code)

    if not emotions:
        return "No selected emotion"

    return " + ".join(emotions)


combination_data = {}

for split, y in y_data.items():

    codes = [
        encode_combination(row)
        for row in y
    ]

    combination_data[split] = codes

# ============================================================
# ALL 32 POSSIBLE COMBINATIONS
# ============================================================

all_combinations = [
    format(i, f"0{len(LABELS)}b")
    for i in range(2 ** len(LABELS))
]

# ============================================================
# DISTRIBUTION TABLE
# ============================================================

distribution_rows = []

for code in all_combinations:

    row = {
        "combination_code": code,
        "combination": combination_name(code),
        "number_of_emotions": code.count("1")
    }

    for split in SPLITS:

        counter = Counter(combination_data[split])

        count = counter.get(code, 0)
        total = len(combination_data[split])

        row[f"{split}_count"] = count
        row[f"{split}_percentage"] = (
            count / total * 100 if total else 0
        )

    distribution_rows.append(row)

distribution_df = pd.DataFrame(distribution_rows)

distribution_df = distribution_df.sort_values(
    by="train_count",
    ascending=False
).reset_index(drop=True)

distribution_path = os.path.join(
    OUTPUT_DIR,
    "label_combination_distribution.csv"
)

distribution_df.to_csv(
    distribution_path,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# UNIQUE COMBINATION STATISTICS
# ============================================================

summary = {}

print("\n" + "=" * 75)
print("UNIQUE COMBINATION STATISTICS")
print("=" * 75)

for split in SPLITS:

    counts = Counter(combination_data[split])

    total = len(combination_data[split])
    unique = len(counts)

    summary[split] = {
        "total_samples": total,
        "unique_combinations": unique,
        "unused_combinations": 32 - unique
    }

    print(f"\n{split.upper()}")
    print("-" * 50)

    print(f"Total samples:              {total:,}")
    print(f"Unique combinations:        {unique}/32")
    print(f"Unused combinations:        {32 - unique}")

    for threshold in SUPPORT_THRESHOLDS:

        supported = sum(
            count >= threshold
            for count in counts.values()
        )

        print(
            f"Combinations with support >= {threshold:2d}: "
            f"{supported:2d}"
        )

    singleton_count = sum(
        count == 1
        for count in counts.values()
    )

    print(f"Singleton combinations:     {singleton_count}")

# ============================================================
# TRAIN COVERAGE OF VALIDATION AND TEST
# ============================================================

train_set = set(combination_data["train"])

coverage_results = {}

print("\n" + "=" * 75)
print("UNSEEN COMBINATIONS")
print("=" * 75)

for split in ["validation", "test"]:

    counts = Counter(combination_data[split])

    unseen = {
        code: count
        for code, count in counts.items()
        if code not in train_set
    }

    unseen_samples = sum(unseen.values())

    total = len(combination_data[split])

    coverage_results[split] = {
        "unseen_unique_combinations": len(unseen),
        "unseen_samples": unseen_samples,
        "unseen_sample_percentage": (
            unseen_samples / total * 100 if total else 0
        ),
        "unseen_details": {
            code: {
                "combination": combination_name(code),
                "count": count
            }
            for code, count in unseen.items()
        }
    }

    print(f"\n{split.upper()}")
    print("-" * 50)

    print(
        f"Unseen unique combinations: "
        f"{len(unseen)}"
    )

    print(
        f"Samples belonging to unseen combinations: "
        f"{unseen_samples:,} / {total:,}"
    )

    print(
        f"Unseen sample percentage: "
        f"{unseen_samples / total * 100:.2f}%"
    )

    if unseen:

        print("\nUnseen combination details:")

        for code, count in sorted(
            unseen.items(),
            key=lambda item: item[1],
            reverse=True
        ):

            print(
                f"  {code} | "
                f"{combination_name(code):40s} | "
                f"{count:,} samples"
            )

# ============================================================
# TRAIN RARE COMBINATIONS
# ============================================================

train_counts = Counter(combination_data["train"])

print("\n" + "=" * 75)
print("RARE TRAIN COMBINATIONS")
print("=" * 75)

rare_rows = []

for code, count in sorted(
    train_counts.items(),
    key=lambda item: item[1]
):

    if count <= 20:

        rare_rows.append({
            "combination_code": code,
            "combination": combination_name(code),
            "train_count": count,
            "train_percentage": count / len(combination_data["train"]) * 100
        })

        print(
            f"{code} | "
            f"{combination_name(code):40s} | "
            f"{count:5,}"
        )

rare_df = pd.DataFrame(rare_rows)

rare_path = os.path.join(
    OUTPUT_DIR,
    "rare_train_combinations.csv"
)

rare_df.to_csv(
    rare_path,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# LABEL CARDINALITY
# ============================================================

print("\n" + "=" * 75)
print("LABEL CARDINALITY")
print("=" * 75)

cardinality_results = {}

for split, y in y_data.items():

    cardinality = y.sum(axis=1)

    values, counts = np.unique(
        cardinality,
        return_counts=True
    )

    cardinality_results[split] = {
        str(int(value)): int(count)
        for value, count in zip(values, counts)
    }

    print(f"\n{split.upper()}")

    for value, count in zip(values, counts):

        print(
            f"{int(value)} active labels: "
            f"{count:,} ({count / len(y) * 100:.2f}%)"
        )

    print(
        f"Average labels per sample: "
        f"{cardinality.mean():.4f}"
    )

# ============================================================
# LABEL POWESET FEASIBILITY INDICATORS
# ============================================================

print("\n" + "=" * 75)
print("LABEL POWERSET FEASIBILITY INDICATORS")
print("=" * 75)

train_unique = len(train_counts)

train_singletons = sum(
    count == 1
    for count in train_counts.values()
)

train_rare_5 = sum(
    count < 5
    for count in train_counts.values()
)

train_rare_10 = sum(
    count < 10
    for count in train_counts.values()
)

val_unseen = coverage_results["validation"]["unseen_sample_percentage"]
test_unseen = coverage_results["test"]["unseen_sample_percentage"]

print(f"Observed Train classes: {train_unique}/32")
print(f"Train singleton classes: {train_singletons}")
print(f"Train classes with support < 5: {train_rare_5}")
print(f"Train classes with support < 10: {train_rare_10}")
print(f"Validation unseen sample rate: {val_unseen:.2f}%")
print(f"Test unseen sample rate: {test_unseen:.2f}%")

print("\nInitial interpretation:")

if train_unique <= 20 and train_rare_10 <= 5 and val_unseen < 5:

    print(
        "PROMISING: Label Powerset appears worth testing."
    )

elif train_unique <= 28 and val_unseen < 15:

    print(
        "POSSIBLE: Label Powerset may be tested, "
        "but rare-class handling needs attention."
    )

else:

    print(
        "RISKY: Label Powerset may suffer from "
        "severe class sparsity or unseen combinations."
    )

# ============================================================
# SAVE SUMMARY
# ============================================================

summary_output = {
    "labels": LABELS,
    "possible_combinations": 32,
    "split_statistics": summary,
    "unseen_combination_analysis": coverage_results,
    "label_cardinality": cardinality_results,
    "train_class_statistics": {
        "unique_classes": train_unique,
        "singleton_classes": train_singletons,
        "classes_support_below_5": train_rare_5,
        "classes_support_below_10": train_rare_10
    }
}

summary_path = os.path.join(
    OUTPUT_DIR,
    "label_powerset_summary.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary_output,
        f,
        ensure_ascii=False,
        indent=4
    )

# ============================================================
# TOP 15 COMBINATIONS
# ============================================================

print("\n" + "=" * 75)
print("TOP 15 TRAIN COMBINATIONS")
print("=" * 75)

print(
    distribution_df[
        [
            "combination_code",
            "combination",
            "train_count",
            "train_percentage",
            "validation_count",
            "test_count"
        ]
    ].head(15).to_string(index=False)
)

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\nGenerated files:")
print("- label_combination_distribution.csv")
print("- rare_train_combinations.csv")
print("- label_powerset_summary.json")

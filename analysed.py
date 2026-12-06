
import pandas as pd

df = pd.read_csv(
    "datasets/processed/unified_emotion_dataset.csv"
)

emotions = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust",
    "surprise"
]

df["active_emotions"] = df[emotions].sum(axis=1)

print("\nSOURCE DISTRIBUTION")
print(df["source"].value_counts())

print("\nZERO LABEL BY SOURCE")

print(
    df.groupby("source")["active_emotions"]
    .apply(lambda x: (x == 0).sum())
)

print("\nEMOTION DISTRIBUTION")

print(
    df.groupby("source")[emotions].sum()
)

print("\nMULTI-LABEL DISTRIBUTION")

print(
    df["active_emotions"]
    .value_counts()
    .sort_index()
)

print("\nLANGUAGE DISTRIBUTION")

print(df["language"].value_counts())


import os
import gc
import json
import random
import warnings
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    hamming_loss,
    accuracy_score,
    precision_recall_curve
)

from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(r"D:\MAFirstTerm\KalanDade")

SPLIT_DIR = (
    PROJECT_DIR
    / "datasets"
    / "processed_mini"
    / "splits"
)

TRAIN_PATH = SPLIT_DIR / "train.csv"
VAL_PATH = SPLIT_DIR / "validation.csv"
TEST_PATH = SPLIT_DIR / "test.csv"

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "minilm"
    / "full_finetuning"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

TEXT_COL = "text_minilm"

LABELS = [
    "anger",
    "fear",
    "happiness",
    "sadness",
    "disgust"
]

SEEDS = [42, 43, 44, 45, 46]

MAX_LENGTH = 160

BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2

EPOCHS = 8
PATIENCE = 2

ENCODER_LR = 2e-5
CLASSIFIER_LR = 1e-4

WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

DROPOUT = 0.2

MAX_GRAD_NORM = 1.0

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 75)
print("LOADING DATA")
print("=" * 75)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

required_columns = [TEXT_COL] + LABELS

for split_name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{split_name} missing columns: {missing}"
        )

    print(f"{split_name}: {df.shape}")

X_train = (
    train_df[TEXT_COL]
    .fillna("")
    .astype(str)
    .tolist()
)

X_val = (
    val_df[TEXT_COL]
    .fillna("")
    .astype(str)
    .tolist()
)

X_test = (
    test_df[TEXT_COL]
    .fillna("")
    .astype(str)
    .tolist()
)

y_train = train_df[LABELS].astype(np.float32).values
y_val = val_df[LABELS].astype(np.float32).values
y_test = test_df[LABELS].astype(np.float32).values

print("\nLabel distribution:")

for i, label in enumerate(LABELS):

    print(
        f"{label:12s} | "
        f"Train positives: {int(y_train[:, i].sum()):5d} | "
        f"Validation: {int(y_val[:, i].sum()):5d} | "
        f"Test: {int(y_test[:, i].sum()):5d}"
    )


# ============================================================
# 4. TOKENIZER
# ============================================================

print("\n" + "=" * 75)
print("LOADING TOKENIZER")
print("=" * 75)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# 5. DATASET
# ============================================================

class EmotionDataset(Dataset):

    def __init__(self, texts, labels=None):

        self.texts = texts
        self.labels = labels

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        item = {
            "text": self.texts[index]
        }

        if self.labels is not None:

            item["labels"] = self.labels[index]

        return item


def collate_fn(batch):

    texts = [
        item["text"]
        for item in batch
    ]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    if "labels" in batch[0]:

        labels = torch.tensor(
            np.array([
                item["labels"]
                for item in batch
            ]),
            dtype=torch.float32
        )

        encoded["labels"] = labels

    return encoded


train_dataset = EmotionDataset(
    X_train,
    y_train
)

val_dataset = EmotionDataset(
    X_val,
    y_val
)

test_dataset = EmotionDataset(
    X_test,
    y_test
)


# ============================================================
# 6. MODEL ARCHITECTURE
# ============================================================

class MiniLMEmotionClassifier(nn.Module):

    def __init__(
        self,
        model_name,
        num_labels,
        dropout
    ):

        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = (
            self.encoder.config.hidden_size
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            hidden_size,
            num_labels
        )

    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        token_embeddings = outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).float()

        # Attention-mask-aware mean pooling
        sum_embeddings = torch.sum(
            token_embeddings * mask,
            dim=1
        )

        sum_mask = torch.clamp(
            mask.sum(dim=1),
            min=1e-9
        )

        pooled_output = (
            sum_embeddings / sum_mask
        )

        pooled_output = self.dropout(
            pooled_output
        )

        logits = self.classifier(
            pooled_output
        )

        return logits


# ============================================================
# 7. DATA LOADERS
# ============================================================

def create_dataloaders(seed):

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP
    )

    return train_loader, val_loader, test_loader


# ============================================================
# 8. PREDICTION FUNCTION
# ============================================================

def predict(
    model,
    loader
):

    model.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():

        for batch in tqdm(
            loader,
            desc="Predicting",
            leave=False
        ):

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = (
                batch["attention_mask"].to(DEVICE)
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

            all_logits.append(
                logits.float().cpu().numpy()
            )

            if "labels" in batch:

                all_labels.append(
                    batch["labels"].numpy()
                )

    logits = np.concatenate(
        all_logits,
        axis=0
    )

    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(logits, -50, 50))
    )

    if all_labels:

        labels = np.concatenate(
            all_labels,
            axis=0
        )

    else:

        labels = None

    return probabilities, labels


# ============================================================
# 9. THRESHOLD OPTIMIZATION
# ============================================================

def find_best_threshold(
    y_true,
    probabilities
):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    if len(thresholds) == 0:

        return 0.5

    denominator = (
        precision[:-1] + recall[:-1]
    )

    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = np.argmax(f1_values)

    return float(
        thresholds[best_index]
    )


# ============================================================
# 10. METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    thresholds
):

    predictions = (
        probabilities >= thresholds.reshape(1, -1)
    ).astype(int)

    metrics = {

        "micro_precision": precision_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        ),

        "micro_recall": recall_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        ),

        "micro_f1": f1_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        ),

        "macro_precision": precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "hamming_loss": hamming_loss(
            y_true,
            predictions
        ),

        "subset_accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "micro_ap": average_precision_score(
            y_true,
            probabilities,
            average="micro"
        ),

        "macro_ap": average_precision_score(
            y_true,
            probabilities,
            average="macro"
        )
    }

    return metrics, predictions


# ============================================================
# 11. PER-LABEL METRICS
# ============================================================

def calculate_per_label_metrics(
    y_true,
    probabilities,
    predictions,
    thresholds,
    seed,
    split_name
):

    rows = []

    for i, label in enumerate(LABELS):

        rows.append({

            "seed": seed,
            "split": split_name,
            "label": label,

            "precision": precision_score(
                y_true[:, i],
                predictions[:, i],
                zero_division=0
            ),

            "recall": recall_score(
                y_true[:, i],
                predictions[:, i],
                zero_division=0
            ),

            "f1": f1_score(
                y_true[:, i],
                predictions[:, i],
                zero_division=0
            ),

            "average_precision": average_precision_score(
                y_true[:, i],
                probabilities[:, i]
            ),

            "threshold": float(
                thresholds[i]
            )
        })

    return rows


# ============================================================
# 12. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    loss_function
):

    model.train()

    total_loss = 0.0

    optimizer.zero_grad(
        set_to_none=True
    )

    for step, batch in enumerate(
        tqdm(
            loader,
            desc="Training",
            leave=False
        )
    ):

        input_ids = batch["input_ids"].to(DEVICE)

        attention_mask = (
            batch["attention_mask"].to(DEVICE)
        )

        labels = batch["labels"].to(DEVICE)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = loss_function(
                logits,
                labels
            )

            loss = (
                loss / GRADIENT_ACCUMULATION_STEPS
            )

        scaler.scale(loss).backward()

        total_loss += (
            loss.item() * GRADIENT_ACCUMULATION_STEPS
        )

        should_update = (
            (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            or (step + 1) == len(loader)
        )

        if should_update:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM
            )

            scaler.step(optimizer)

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

            scheduler.step()

    return total_loss / len(loader)


# ============================================================
# 13. VALIDATION LOSS
# ============================================================

def calculate_validation_loss(
    model,
    loader,
    loss_function
):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for batch in tqdm(
            loader,
            desc="Validation Loss",
            leave=False
        ):

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = (
                batch["attention_mask"].to(DEVICE)
            )

            labels = batch["labels"].to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                loss = loss_function(
                    logits,
                    labels
                )

            total_loss += loss.item()

    return total_loss / len(loader)


# ============================================================
# 14. RUN EXPERIMENT
# ============================================================

print("\n" + "=" * 75)
print("FULL FINE-TUNING")
print("=" * 75)

print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("Model:", MODEL_NAME)
print("Seeds:", SEEDS)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print(
    "Effective batch size:",
    BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
)


all_seed_results = []
all_label_results = []
all_epoch_history = []

metric_names = [
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "hamming_loss",
    "subset_accuracy",
    "micro_ap",
    "macro_ap"
]


# ============================================================
# 15. SEED LOOP
# ============================================================

for seed in SEEDS:

    print("\n" + "#" * 75)
    print(f"STARTING SEED {seed}")
    print("#" * 75)

    set_seed(seed)

    seed_dir = OUTPUT_DIR / f"seed_{seed}"

    seed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train_loader, val_loader, test_loader = (
        create_dataloaders(seed)
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = MiniLMEmotionClassifier(
        model_name=MODEL_NAME,
        num_labels=len(LABELS),
        dropout=DROPOUT
    ).to(DEVICE)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    loss_function = nn.BCEWithLogitsLoss()

    # --------------------------------------------------------
    # Optimizer with separate learning rates
    # --------------------------------------------------------

    no_decay = [
        "bias",
        "LayerNorm.weight"
    ]

    optimizer_groups = [

        {
            "params": [
                p for n, p in model.encoder.named_parameters()
                if not any(
                    nd in n for nd in no_decay
                )
            ],
            "lr": ENCODER_LR,
            "weight_decay": WEIGHT_DECAY
        },

        {
            "params": [
                p for n, p in model.encoder.named_parameters()
                if any(
                    nd in n for nd in no_decay
                )
            ],
            "lr": ENCODER_LR,
            "weight_decay": 0.0
        },

        {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LR,
            "weight_decay": WEIGHT_DECAY
        }
    ]

    optimizer = torch.optim.AdamW(
        optimizer_groups
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    updates_per_epoch = int(
        np.ceil(
            len(train_loader)
            / GRADIENT_ACCUMULATION_STEPS
        )
    )

    total_steps = (
        updates_per_epoch * EPOCHS
    )

    warmup_steps = int(
        total_steps * WARMUP_RATIO
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    # --------------------------------------------------------
    # Early stopping state
    # --------------------------------------------------------

    best_val_macro_ap = -1.0

    best_epoch = 0

    patience_counter = 0

    best_checkpoint_path = (
        seed_dir / "best_model_state.pt"
    )

    history = []

    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "-" * 70)
        print(
            f"Seed {seed} | Epoch {epoch}/{EPOCHS}"
        )
        print("-" * 70)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            loss_function
        )

        val_loss = calculate_validation_loss(
            model,
            val_loader,
            loss_function
        )

        val_probabilities, val_labels = predict(
            model,
            val_loader
        )

        # Macro AP is threshold-independent.
        val_macro_ap = average_precision_score(
            val_labels,
            val_probabilities,
            average="macro"
        )

        val_micro_ap = average_precision_score(
            val_labels,
            val_probabilities,
            average="micro"
        )

        epoch_result = {

            "seed": seed,
            "epoch": epoch,

            "train_loss": train_loss,
            "validation_loss": val_loss,

            "validation_macro_ap": val_macro_ap,
            "validation_micro_ap": val_micro_ap,

            "learning_rate_encoder": (
                optimizer.param_groups[0]["lr"]
            ),

            "learning_rate_classifier": (
                optimizer.param_groups[2]["lr"]
            )
        }

        history.append(epoch_result)

        all_epoch_history.append(
            epoch_result
        )

        print(f"Train Loss: {train_loss:.5f}")
        print(f"Validation Loss: {val_loss:.5f}")
        print(f"Validation Macro-AP: {val_macro_ap:.5f}")
        print(f"Validation Micro-AP: {val_micro_ap:.5f}")

        # ----------------------------------------------------
        # Save best checkpoint based on Validation Macro AP
        # ----------------------------------------------------

        if val_macro_ap > best_val_macro_ap:

            best_val_macro_ap = val_macro_ap

            best_epoch = epoch

            patience_counter = 0

            torch.save(
                model.state_dict(),
                best_checkpoint_path
            )

            print(
                "Best checkpoint updated."
            )

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:

            print(
                "Early stopping triggered."
            )

            break

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        seed_dir / "training_history.csv",
        index=False
    )

    print("\nBest epoch:", best_epoch)

    print(
        "Best Validation Macro-AP:",
        round(best_val_macro_ap, 5)
    )

    # ========================================================
    # LOAD BEST CHECKPOINT
    # ========================================================

    model.load_state_dict(
        torch.load(
            best_checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    # ========================================================
    # VALIDATION PREDICTIONS
    # ========================================================

    val_probabilities, val_labels = predict(
        model,
        val_loader
    )

    # --------------------------------------------------------
    # Tune thresholds on Validation only
    # --------------------------------------------------------

    thresholds = np.zeros(
        len(LABELS),
        dtype=np.float32
    )

    for i, label in enumerate(LABELS):

        thresholds[i] = find_best_threshold(
            val_labels[:, i],
            val_probabilities[:, i]
        )

        print(
            f"{label} threshold: "
            f"{thresholds[i]:.5f}"
        )

    val_metrics, val_predictions = calculate_metrics(
        val_labels,
        val_probabilities,
        thresholds
    )

    # ========================================================
    # TEST EVALUATION
    # ========================================================

    print("\nEvaluating Test...")

    test_probabilities, test_labels = predict(
        model,
        test_loader
    )

    test_metrics, test_predictions = calculate_metrics(
        test_labels,
        test_probabilities,
        thresholds
    )

    # ========================================================
    # SAVE SEED RESULTS
    # ========================================================

    seed_result = {

        "seed": seed,

        "best_epoch": best_epoch,

        "best_validation_macro_ap": (
            best_val_macro_ap
        )
    }

    for metric, value in val_metrics.items():

        seed_result[
            f"validation_{metric}"
        ] = value

    for metric, value in test_metrics.items():

        seed_result[
            f"test_{metric}"
        ] = value

    all_seed_results.append(
        seed_result
    )

    # ========================================================
    # PER-LABEL RESULTS
    # ========================================================

    all_label_results.extend(
        calculate_per_label_metrics(
            test_labels,
            test_probabilities,
            test_predictions,
            thresholds,
            seed,
            "test"
        )
    )

    # ========================================================
    # SAVE THRESHOLDS
    # ========================================================

    threshold_data = {

        "seed": seed,

        "best_epoch": best_epoch,

        "thresholds": {
            label: float(thresholds[i])
            for i, label in enumerate(LABELS)
        },

        "validation_metrics": val_metrics,

        "test_metrics": test_metrics
    }

    with open(
        seed_dir / "final_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            threshold_data,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ========================================================
    # SAVE TEST PREDICTIONS
    # ========================================================

    prediction_df = pd.DataFrame({
        "seed": np.full(
            len(test_labels),
            seed
        )
    })

    for i, label in enumerate(LABELS):

        prediction_df[
            f"{label}_true"
        ] = test_labels[:, i]

        prediction_df[
            f"{label}_probability"
        ] = test_probabilities[:, i]

        prediction_df[
            f"{label}_prediction"
        ] = test_predictions[:, i]

    prediction_df.to_csv(
        seed_dir / "test_predictions.csv",
        index=False
    )

    # ========================================================
    # SAVE TOKENIZER
    # ========================================================

    tokenizer.save_pretrained(
        seed_dir / "tokenizer"
    )

    # ========================================================
    # SAVE MODEL CONFIG
    # ========================================================

    model.encoder.config.save_pretrained(
        seed_dir / "model_config"
    )

    # ========================================================
    # SEED SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print(f"SEED {seed} FINAL RESULTS")
    print("=" * 70)

    print(
        "Validation Macro-F1:",
        round(val_metrics["macro_f1"], 4)
    )

    print(
        "Test Macro-F1:",
        round(test_metrics["macro_f1"], 4)
    )

    print(
        "Test Micro-F1:",
        round(test_metrics["micro_f1"], 4)
    )

    print(
        "Test Macro-AP:",
        round(test_metrics["macro_ap"], 4)
    )

    # ========================================================
    # CLEANUP
    # ========================================================

    del model
    del optimizer
    del scheduler
    del scaler

    del train_loader
    del val_loader
    del test_loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# 16. SAVE AGGREGATED RESULTS
# ============================================================

print("\n" + "=" * 75)
print("AGGREGATING RESULTS")
print("=" * 75)

seed_results_df = pd.DataFrame(
    all_seed_results
)

seed_results_df.to_csv(
    OUTPUT_DIR / "metrics_per_seed.csv",
    index=False
)

epoch_history_df = pd.DataFrame(
    all_epoch_history
)

epoch_history_df.to_csv(
    OUTPUT_DIR / "all_training_history.csv",
    index=False
)

label_results_df = pd.DataFrame(
    all_label_results
)

label_results_df.to_csv(
    OUTPUT_DIR / "test_per_label_metrics.csv",
    index=False
)


# ============================================================
# 17. MEAN AND STANDARD DEVIATION
# ============================================================

summary_rows = []

for metric in metric_names:

    values = seed_results_df[
        f"test_{metric}"
    ].values

    summary_rows.append({

        "metric": metric,

        "mean": np.mean(values),

        "std": np.std(
            values,
            ddof=1
        )
    })

summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    OUTPUT_DIR / "test_metrics_summary.csv",
    index=False
)


# ============================================================
# 18. PER-LABEL AGGREGATION
# ============================================================

label_summary = (
    label_results_df
    .groupby("label")
    .agg({
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "f1": ["mean", "std"],
        "average_precision": ["mean", "std"],
        "threshold": ["mean", "std"]
    })
)

label_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in label_summary.columns
]

label_summary = label_summary.reset_index()

label_summary.to_csv(
    OUTPUT_DIR / "test_per_label_summary.csv",
    index=False
)


# ============================================================
# 19. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FULL FINE-TUNING FINAL TEST RESULTS")
print("=" * 75)

print("\nOverall Metrics:")
print(
    summary_df.to_string(
        index=False
    )
)

print("\nPer-label Metrics:")
print(
    label_summary.to_string(
        index=False
    )
)

print("\nBest Epochs:")

print(
    seed_results_df[
        ["seed", "best_epoch", "best_validation_macro_ap"]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("EXPERIMENT COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)

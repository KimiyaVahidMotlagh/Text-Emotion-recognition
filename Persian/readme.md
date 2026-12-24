# Persian Multi-Label Emotion Recognition

A comparative study of classical Machine Learning and Transformer-based approaches for **Persian multi-label emotion classification**.

The project investigates how effectively different text representation and classification strategies can identify multiple emotions expressed in Persian text. It covers dataset integration, preprocessing, exploratory data analysis, classical ML baselines, multilingual MiniLM embeddings, Few-shot learning, and full fine-tuning.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Definition](#problem-definition)
- [Emotion Categories](#emotion-categories)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Experimental Pipeline](#experimental-pipeline)
- [Models and Experiments](#models-and-experiments)
- [Evaluation Methodology](#evaluation-methodology)
- [Experimental Results](#experimental-results)
- [Final Model](#final-model)
- [Inference](#inference)
- [Project Structure](#project-structure)
- [Technologies](#technologies)
- [Reproducibility](#reproducibility)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Project Overview

Emotion recognition is a challenging Natural Language Processing (NLP) task, particularly for languages with limited labeled resources and complex linguistic characteristics.

This project focuses on Persian text and formulates emotion recognition as a **multi-label classification problem** rather than a single-label classification task.

A text may express multiple emotions simultaneously, or it may not contain any of the target emotions.

The main objectives are:

1. Integrate and prepare Persian emotion datasets.
2. Investigate label distribution, imbalance, and dataset characteristics.
3. Establish classical Machine Learning baselines using TF-IDF representations.
4. Evaluate multilingual MiniLM as a contextual text encoder.
5. Compare frozen-embedding Few-shot learning with full model fine-tuning.
6. Develop a reusable model for direct inference on unseen Persian text.

## Problem Definition

Given a Persian text, the objective is to predict a binary vector containing five emotion labels:

y = [y1, y2, y3, y4, y5]

Unlike multi-class classification, multiple labels can be active for a single text.

The task also supports samples with no active target emotion.

## Emotion Categories

The project uses five emotion categories:

| Label | Description |
|---|---|
| Anger | Anger, frustration, and irritation |
| Fear | Fear, anxiety, and apprehension |
| Happiness | Happiness, joy, and positive excitement |
| Sadness | Sadness, sorrow, and disappointment |
| Disgust | Disgust, aversion, and repulsion |

The original label spaces were harmonized into these five categories. The ArmanEmo `SURPRISE` category was excluded to maintain a consistent five-label task.

## Dataset

The project combines Persian emotion resources, primarily:

- **ArmanEmo**
- **EmoPars**

### Dataset Characteristics

- Language: Persian (Farsi)
- Task: Multi-label emotion classification
- Number of target labels: 5
- Label representation: Binary
- Data sources: ArmanEmo and EmoPars
- Class distribution: Highly imbalanced
- No-emotion samples: Retained

A substantial proportion of the dataset contains no active target emotion. These samples were retained because they represent valid negative examples and are important for realistic multi-label prediction.

### Final Experimental Splits

The MiniLM experiments use the following split configuration:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 26,093 | 70% |
| Validation | 3,728 | 10% |
| Test | 7,455 | 20% |
| **Total** | **37,276** | **100%** |

The split validation process confirmed:

- No duplicate-text leakage across training, validation, and test sets.
- Comparable label prevalence across the three splits.
- All-zero samples were retained.
- Duplicate groups with conflicting labels were retained in their assigned splits rather than merged.

The final split contains 74 duplicate groups, with 13 groups having conflicting labels. No duplicate leakage between splits was detected.

### Label Distribution

Approximate label prevalence:

| Emotion | Percentage |
|---|---:|
| Anger | 7.27% |
| Fear | 4.04% |
| Happiness | 4.25% |
| Sadness | 7.86% |
| Disgust | 4.92% |

Approximately 73.59% of the final experimental samples have no active emotion label.

This makes class imbalance and negative-sample handling important considerations throughout the experiments.

## Data Preprocessing

The preprocessing pipeline was designed to prepare Persian text for both sparse lexical representations and transformer-based contextual representations.

Main preprocessing objectives included:

- Whitespace normalization and trimming.
- Handling irregular spacing.
- Normalizing apostrophes and contractions where applicable.
- Handling repeated and unusual characters.
- Normalizing URLs using a dedicated token.
- Replacing emojis and emoticons with descriptive tokens.
- Generating representations suitable for different model families.

### Multiple Text Representations

The preprocessing stage produces representations for different experiments:

| Representation | Purpose |
|---|---|
| Normalized text | Cleaned Persian text |
| Word TF-IDF | Word-level lexical features |
| Character TF-IDF | Character-level patterns |
| MiniLM text | Transformer tokenization and contextual encoding |

For classical ML experiments, word-level and character-level TF-IDF features were combined.

For transformer experiments, the `text_minilm` representation was used.

## Experimental Pipeline

The project follows a structured experimental workflow:

1. Dataset integration and label harmonization.
2. Exploratory Data Analysis (EDA).
3. Text preprocessing and normalization.
4. Duplicate analysis and split validation.
5. Classical Machine Learning baselines.
6. Frozen MiniLM embedding experiments.
7. MiniLM full fine-tuning.
8. Validation-based threshold optimization.
9. Final test evaluation.
10. Model checkpoint selection and inference preparation.

## Models and Experiments

### 1. Classical Machine Learning

The classical experiments use TF-IDF representations to establish lexical-feature baselines.

The evaluated approaches include:

- Support Vector Machine (SVM)
- Random Forest
- XGBoost

Word-level and character-level representations were investigated.

#### SVM

The selected SVM configuration included:

- `C = 0.05`
- `class_weight = balanced`
- `dual = True`
- `loss = hinge`

#### Random Forest

The selected configuration included:

- `n_estimators = 600`
- `min_samples_leaf = 4`
- `max_depth = 40`
- `max_features = sqrt`
- `class_weight = balanced`

#### XGBoost

The selected configuration included:

- `n_estimators = 600`
- `max_depth = 5`
- `learning_rate = 0.1`
- `gamma = 0.3`
- `colsample_bytree = 0.9`

The classical experiments highlighted the difficulty of identifying multiple emotions from sparse lexical features, especially for less frequent labels.

### 2. Frozen MiniLM Embeddings

The second experimental stage investigates multilingual MiniLM without updating its encoder weights.

**Base model:**

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

The encoder generates contextual sentence embeddings. These embeddings are then used by separate classification approaches.

Evaluated classifiers:

- Logistic Regression
- K-Nearest Neighbors
- Prototype-based classification

#### Few-shot Learning Strategy

The experiments use different positive-example budgets per label:

\[
K \in \{5,10,20,50,100,200,500\}
\]

Two sampling strategies were investigated:

- **Balanced:** Equal positive and negative sample budgets.
- **Prevalence-matched:** Negative samples are selected according to the original training-set label prevalence.

The best configuration was selected using validation Macro-F1.

**Best configuration:**

- Classifier: Logistic Regression
- Positive-example budget: 500 per label
- Sampling: Prevalence-matched
- Number of independent seeds: 5

The 500-example setting represents a low-resource label-budget experiment with frozen embeddings, rather than a conventional few-shot setting with only a few total training examples.

### 3. Full MiniLM Fine-tuning

The third stage allows the encoder itself to adapt to the Persian emotion classification task.

**Base model:**

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

#### Architecture

The classification architecture consists of:

1. Multilingual MiniLM Encoder.
2. Attention-mask-aware Mean Pooling.
3. Dropout layer.
4. Fully connected classification head.
5. Five independent sigmoid outputs.

The resulting architecture is:

\[
\text{Persian Text}
\rightarrow
\text{MiniLM}
\rightarrow
\text{Mean Pooling}
\rightarrow
\text{Dropout}
\rightarrow
\text{Linear}(384,5)
\rightarrow
\text{Sigmoid}
\]

#### Training Configuration

| Parameter | Value |
|---|---:|
| Hidden size | 384 |
| Transformer layers | 12 |
| Attention heads | 12 |
| Maximum sequence length | 160 |
| Encoder learning rate | \(2 \times 10^{-5}\) |
| Classifier learning rate | \(1 \times 10^{-4}\) |
| Weight decay | 0.01 |
| Dropout | 0.2 |
| Batch size | 16 |
| Gradient accumulation | 2 |
| Effective batch size | 32 |
| Maximum epochs | 8 |
| Early stopping patience | 2 |
| Number of seeds | 5 |
| Optimizer | AdamW |
| Loss function | BCEWithLogitsLoss |
| Mixed precision | FP16 on CUDA |

The model was trained using five independent random seeds:

`42, 43, 44, 45, 46`

The best checkpoint was selected based on validation Macro Average Precision (Macro-AP).

Early stopping was used to reduce overfitting.

## Evaluation Methodology

The task is evaluated using multiple complementary metrics.

### Classification Metrics

- Micro Precision
- Micro Recall
- Micro F1-score
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score

### Ranking and Multi-label Metrics

- Micro Average Precision (Micro-AP)
- Macro Average Precision (Macro-AP)
- Hamming Loss
- Subset Accuracy

Macro-F1 gives equal importance to each emotion category, while Micro-F1 aggregates predictions across all labels.

Average Precision evaluates the quality of probability rankings independently of a fixed classification threshold.

### Threshold Optimization

The model produces five independent probabilities:

\[
p = [p_1,p_2,p_3,p_4,p_5]
\]

A separate threshold is optimized for each emotion using the validation set.

The final prediction is:

\[
\hat{y_i} =
\begin{cases}
1 & p_i \geq t_i \\
0 & p_i < t_i
\end{cases}
\]

Thresholds are never optimized on the test set.

The test set is reserved for final evaluation.

## Experimental Results

### Classical ML Baselines

The strongest reported classical baseline was the word + character TF-IDF SVM.

| Model | Feature Set | Test Micro-F1 |
|---|---|---:|
| SVM | Word + Character TF-IDF | 0.268 |
| Random Forest | Word + Character TF-IDF | 0.250 |

XGBoost was also evaluated but showed weaker recall in the reported experiments.

### Frozen MiniLM vs Full Fine-tuning

The following table compares the best frozen-embedding configuration with full fine-tuning.

| Metric | Frozen MiniLM (K=500) | Full Fine-tuning |
|---|---:|---:|
| Micro Precision | 0.2198 | 0.3778 |
| Micro Recall | 0.3263 | 0.3136 |
| Micro F1 | 0.2607 | 0.3388 |
| Macro Precision | 0.3305 | 0.4475 |
| Macro Recall | 0.3150 | 0.3244 |
| Macro F1 | 0.2902 | **0.3626** |
| Weighted F1 | 0.2757 | **0.3451** |
| Hamming Loss | 0.1051 | **0.0695** |
| Subset Accuracy | 0.5705 | **0.7037** |
| Micro-AP | 0.2296 | **0.3144** |
| Macro-AP | 0.2315 | **0.3191** |

All results are means across five independent seeds, with standard deviations reported in the full experiment output files.

### Main Finding

Full fine-tuning substantially outperformed frozen MiniLM embeddings.

Macro-F1 improved from:

\[
0.2902 \rightarrow 0.3626
\]

This corresponds to an absolute improvement of approximately **7.24 percentage points**.

Macro-AP also improved:

\[
0.2315 \rightarrow 0.3191
\]

The improvement in Average Precision indicates that fine-tuning enhanced the model's ability to rank relevant emotion labels, not merely its threshold-based classification behavior.

### Full Fine-tuning: Per-label Test Results

The following results are averaged across the five independent seeds.

| Emotion | Precision | Recall | F1 | Average Precision |
|---|---:|---:|---:|---:|
| Anger | 0.3735 | 0.2690 | 0.3047 | 0.3033 |
| Disgust | 0.5965 | 0.2738 | 0.3750 | 0.3293 |
| Fear | 0.6443 | 0.4246 | **0.5111** | **0.4474** |
| Happiness | 0.3489 | 0.3533 | 0.3426 | 0.2912 |
| Sadness | 0.2744 | 0.3012 | 0.2796 | 0.2245 |

### Per-label Observations

- **Fear** achieved the strongest F1-score and Average Precision.
- **Disgust** achieved high precision but relatively low recall.
- **Happiness** showed relatively balanced precision and recall.
- **Anger** and **Sadness** remain challenging categories.
- Sadness had the lowest Average Precision, indicating that distinguishing this category remains an important area for improvement.

### Best Checkpoint

The selected checkpoint is from Seed 42.

| Metric | Validation | Test |
|---|---:|---:|
| Micro-F1 | 0.3651 | 0.3476 |
| Macro-F1 | 0.3786 | 0.3676 |
| Macro-AP | **0.3380** | 0.3282 |

Seed 42 was selected because it achieved the highest validation Macro-AP among the five runs.

Its test metrics are reported for final evaluation and were not used for checkpoint selection.

## Final Model

The current best-performing model is the fully fine-tuned multilingual MiniLM classifier.

**Selected checkpoint:**

`seed_42/best_model_state.pt`

**Base encoder:**

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

**Best epoch:** 3

**Validation Macro-AP:** 0.3380

**Test Macro-F1:** 0.3676

The final model uses a five-output classification head and independent validation-optimized thresholds.

### Optimized Thresholds

| Emotion | Threshold |
|---|---:|
| Anger | 0.2141 |
| Fear | 0.5131 |
| Happiness | 0.2760 |
| Sadness | 0.1252 |
| Disgust | 0.0858 |

These thresholds are part of the inference configuration and must be preserved when deploying the model.

## Inference

The intended inference workflow loads the trained checkpoint and tokenizer once, then performs direct prediction on new Persian text.

For each input, the model returns:

- Probability for each emotion.
- Binary prediction for each emotion.
- Label-specific decision threshold.

The inference interface supports both single-text and batch prediction.

Example output format:

| Emotion | Probability | Prediction |
|---|---:|---:|
| Anger | 0.82 | 1 |
| Fear | 0.13 | 0 |
| Happiness | 0.04 | 0 |
| Sadness | 0.71 | 1 |
| Disgust | 0.09 | 0 |

*Values above are illustrative, not actual model predictions.*

## Project Structure

The main project directory is organized around datasets, preprocessing, experiments, reports, and trained models.

```text
KalanDade/
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── processed_mini/
│       └── splits/
│           ├── train.csv
│           ├── validation.csv
│           └── test.csv
│
├── preprocessing/
│
├── reports/
│   └── minilm/
│       └── full_finetuning/
│           ├── all_training_history.csv
│           ├── metrics_per_seed.csv
│           ├── test_metrics_summary.csv
│           ├── test_per_label_metrics.csv
│           ├── test_per_label_summary.csv
│           │
│           ├── seed_42/
│           │   ├── best_model_state.pt
│           │   ├── final_results.json
│           │   ├── training_history.csv
│           │   ├── test_predictions.csv
│           │   ├── model_config/
│           │   └── tokenizer/
│           │
│           ├── seed_43/
│           ├── seed_44/
│           ├── seed_45/
│           └── seed_46/
│
├── models/
│   └── minilm_emotion_best/
│
└── predict_minilm.py
```

The structure above describes the main experimental artifacts. Individual script names and additional files may differ between development versions.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- CUDA
- TF-IDF
- NLP
- Multi-label Classification
- Transfer Learning
- Fine-tuning

## Reproducibility

The MiniLM experiments use five independent seeds:

`42, 43, 44, 45, 46`

The experimental protocol maintains:

- Fixed train, validation, and test splits.
- Validation-based model selection.
- Validation-only threshold optimization.
- Independent test evaluation.
- Saved model checkpoints.
- Training-history and evaluation CSV files.
- Per-label metrics.

The full fine-tuning experiment uses mixed precision on CUDA-compatible hardware.

## Limitations and Future Work

Although full fine-tuning outperformed the frozen-embedding approach, several challenges remain.

1. **Class imbalance:** Some emotions have substantially fewer positive samples.
2. **Low recall:** Anger and Disgust still require improvement.
3. **Sadness classification:** This category has the lowest Average Precision.
4. **Persian linguistic complexity:** Informal writing, spelling variations, and contextual ambiguity remain difficult.
5. **Label ambiguity:** Some texts can reasonably express multiple emotions, while others may be difficult to annotate consistently.

Potential future research directions include:

- LoRA-based fine-tuning.
- Alternative Persian or multilingual transformer encoders.
- Improved imbalance-aware learning objectives.
- More systematic threshold calibration.
- Error analysis and qualitative inspection of misclassified samples.
- Comparison of different pooling strategies.
- Robustness evaluation on unseen Persian text domains.

---

## Conclusion

This project presents an experimental comparison of classical Machine Learning and transformer-based approaches for Persian multi

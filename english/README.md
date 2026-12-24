# Multi-label English Text Emotion Recognition

## 1. Project Overview

This project investigates multi-label emotion recognition in English text using classical machine learning and transformer-based approaches.

The main objective is to compare different preprocessing strategies, feature representations, training configurations, and classification models for detecting emotions in natural language.

## 2. Research Objectives

- Compare classical machine learning and transformer-based models.
- Investigate the effectiveness of basic and enhanced text preprocessing.
- Evaluate word-level and character-level TF-IDF representations.
- Analyze the effect of training sample size on frozen MiniLM performance.
- Improve classification performance through hyperparameter and decision threshold optimization.
- Examine model performance and classification errors across individual emotions.

## 3. Dataset

The English component uses the GoEmotions dataset, consisting of annotated Reddit comments.

Five target emotions were selected:

- Anger
- Fear
- Joy
- Sadness
- Disgust

The task is formulated as multi-label classification. A text may contain multiple target emotions or none of the selected emotions.

| Dataset Split | Samples |
|---|---:|
| Training | 43,211 |
| Validation | 5,416 |
| Test | 5,427 |
| Total | 54,054 |

Samples without any of the five target emotions were retained.

## 4. Methodology

### Text Preprocessing

Two preprocessing strategies were investigated:

**Basic preprocessing**

- Whitespace normalization
- Preservation of the original textual structure

**Enhanced preprocessing**

- Apostrophe normalization
- Context-aware contraction expansion
- Emoji and emoticon conversion
- Repeated-character normalization
- URL and special-token replacement
- Whitespace normalization

### Feature Extraction

Classical machine learning models:

- Word-level TF-IDF
- Character-level TF-IDF
- Combined word and character TF-IDF
- Multiple feature dimensions

Transformer-based models:

- MiniLM sentence embeddings
- 384-dimensional frozen representations
- End-to-end transformer fine-tuning

### Classification Models

- Linear Support Vector Machine
- Random Forest
- XGBoost
- Frozen MiniLM with prototype-based classification
- Frozen MiniLM with Logistic Regression
- Fine-tuned MiniLM

### Optimization Strategies

- Hyperparameter tuning
- Class weighting
- Feature configuration optimization
- Emotion-specific decision threshold optimization
- Limited-data training experiments
- Full-data training
- Transformer fine-tuning

## 5. Experimental Pipeline

```text
GoEmotions Dataset
        |
Data Preparation
        |
Basic / Enhanced Preprocessing
        |
Feature Extraction / Tokenization
        |
Model Training
        |
Validation and Optimization
        |
Decision Threshold Selection
        |
Final Test Evaluation
        |
Scientific Results Analysis
```

## 6. Evaluation Metrics

The following metrics were used:

- Micro Precision
- Micro Recall
- Micro F1
- Macro Precision
- Macro Recall
- Macro F1
- Per-class F1

Macro F1 was prioritized during model selection because of the imbalanced distribution of target emotions.

## 7. Final Results

The following results correspond to configurations selected using validation performance and evaluated on the English test set.

| Model | Micro F1 | Macro F1 |
|---|---:|---:|
| MiniLM Fine-tuned | 56.00% | 57.31% |
| Linear SVM | 53.10% | 54.06% |
| Random Forest | 50.53% | 51.01% |
| MiniLM Frozen Full-data | 41.37% | 43.01% |

XGBoost optimization is managed separately and is not included in this final comparison.

![Final Model Comparison](results/analysis/final_model_comparison.png)

## 8. Scientific Analysis

The project includes the following analyses:

- Final model comparison
- Baseline versus optimized performance
- Controlled preprocessing comparison
- Feature ablation
- Per-class performance
- MiniLM learning curve
- Classical model error analysis
- Research limitations

### Key Findings

- Fine-tuned MiniLM achieved the highest Macro F1 among the configurations in the final comparison.
- Linear SVM optimization improved test Macro F1 by approximately 5.85 percentage points.
- Enhanced preprocessing did not consistently improve emotion recognition performance.
- Increasing combined TF-IDF feature dimensions improved validation performance in the initial feature ablation experiments.
- Frozen MiniLM benefited from additional training samples, with diminishing returns beyond 400-shot in the evaluated configurations.
- Fear was the best-recognized emotion across the four configurations in the final comparison.

### Feature Ablation

![Feature Ablation](results/analysis/feature_ablation.png)

### MiniLM Learning Curve

![MiniLM Learning Curve](results/analysis/minilm_learning_curve.png)

### Per-class Performance

![Per-class Performance](results/analysis/per_class_comparison.png)

## 9. Project Structure

```text
english/
├── data/
├── features/
├── models/
├── notebooks/
├── results/
│   ├── analysis/
│   ├── classical_final/
│   └── minilm/
├── requirements.txt
├── requirements-colab.txt
└── README.md
```

Generated features, trained model weights, and temporary checkpoints are stored locally and excluded from Git version control.

## 10. Notebook Organization

| Notebook | Purpose |
|---|---|
| 01_Data_Loading.ipynb | Data preparation and preprocessing |
| 04_Feature_Extraction.ipynb | TF-IDF feature extraction |
| 05_Linear_SVM.ipynb | Baseline SVM training |
| 06_Random_Forest.ipynb | Baseline Random Forest training |
| 07_XGBoost.ipynb | Baseline XGBoost training |
| 08_MiniLM.ipynb | Frozen MiniLM experiments and evaluation |
| 09_Classical_Models_Ablation.ipynb | Feature ablation and classical model optimization |
| 10_Random_Forest_Optimization.ipynb | Random Forest optimization |
| 11_XGBoost_Optimization.ipynb | XGBoost optimization experiments |
| 12_MiniLM_Fine_Tuning.ipynb | Transformer fine-tuning and evaluation |
| 13_Classical_Models_Final_Evaluation.ipynb | Final classical model evaluation |
| 14_Results_Analysis.ipynb | Scientific analysis and visualization |

## 11. Execution Environment

Experiments were conducted using:

- Visual Studio Code
- Jupyter Notebook
- Google Colab
- CPU, Apple MPS, and NVIDIA GPU environments

Local dependency versions are documented in `requirements.txt`.

Additional Colab dependencies are documented in `requirements-colab.txt`.

Some notebooks contain environment-specific paths and require access to previously generated features or model artifacts. These paths must be adapted when running the project in a different environment.

Complete reproduction in a fresh environment has not yet been verified.

## 12. Research Limitations

- Limited coverage of the original emotion categories.
- Imbalanced target label distribution.
- Limited hyperparameter search space.
- No separate ablation of individual preprocessing operations.
- Single-seed evaluation for final classical models and fine-tuning.
- No external dataset validation.
- No statistical significance testing.
- Baseline test results were observed before subsequent optimization.
- Sample-level error analysis was limited to classical models.

## 13. Future Work

- External dataset evaluation
- Multi-seed fine-tuning experiments
- Statistical significance analysis
- Individual preprocessing ablation
- Detailed qualitative error analysis
- Interactive emotion recognition interface

## 14. Dataset Reference

Demszky et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions.

https://github.com/google-research/google-research/tree/master/goemotions
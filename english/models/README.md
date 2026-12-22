# English Emotion Recognition Models

This directory contains trained models, optimized classifiers, decision thresholds, feature vectorizers, and model checkpoints for multi-label English emotion recognition.

## Classical Machine Learning Models

| File | Description |
|---|---|
| `linear_svm.joblib` | Baseline Linear SVM |
| `linear_svm_optimized_basic.joblib` | Optimized Linear SVM with basic preprocessing |
| `linear_svm_optimized_enhanced.joblib` | Optimized Linear SVM with enhanced preprocessing |
| `random_forest.joblib` | Baseline Random Forest |
| `random_forest_optimized_basic.joblib` | Optimized Random Forest with basic preprocessing |
| `random_forest_optimized_enhanced.joblib` | Optimized Random Forest with enhanced preprocessing |

The optimized model bundles include trained classifiers, decision thresholds, fitted TF-IDF vectorizers, target labels, and model configuration parameters.

## MiniLM Models

Base model: `sentence-transformers/all-MiniLM-L6-v2`

Embedding dimension: 384

### Frozen MiniLM

- `minilm/minilm_frozen_full_data.joblib`: Trained logistic regression classifiers using frozen MiniLM embeddings.
- `minilm/minilm_checkpoint.joblib`: Experimental configurations, selected training indices, and optimized thresholds.

### Fine-tuned MiniLM

The `minilm/fine_tuned/` directory contains:

- `model.safetensors`: Fine-tuned model weights.
- `config.json`: Model architecture configuration.
- `tokenizer.json`: Tokenizer definition.
- `tokenizer_config.json`: Tokenizer configuration.
- `emotion_config.json`: Target labels, optimized thresholds, and experimental settings.
- `training_args.bin`: Training arguments.

## Final Model Performance

Results on the English test set:

| Model | Micro F1 | Macro F1 |
|---|---:|---:|
| MiniLM Fine-tuned | 56.00% | 57.31% |
| Linear SVM Basic | 53.10% | 54.06% |
| Random Forest Basic | 50.53% | 51.01% |
| MiniLM Frozen Full-data | 41.37% | 43.01% |

Final classical configurations were selected using validation performance.

## Model Storage

Trained model weights and generated feature files are excluded from Git version control to avoid uploading large binary files.

The files listed above are stored locally. Running inference requires access to the corresponding model artifacts and compatible software dependencies.

XGBoost optimization artifacts are managed separately.
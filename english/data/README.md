# English Dataset — GoEmotions

## Dataset Overview

The English component of this project uses the GoEmotions dataset for multi-label text-based emotion recognition.

GoEmotions contains English Reddit comments annotated with 27 emotion categories and a neutral category.

## Target Emotions

This project focuses on five selected emotions:

- Anger
- Fear
- Joy
- Sadness
- Disgust

Multiple emotions may be assigned to a single text. Samples containing none of the five target emotions are retained.

## Dataset Splits

| Split | Samples |
|---|---:|
| Training | 43,211 |
| Validation | 5,416 |
| Test | 5,427 |
| Total | 54,054 |

## Target Label Distribution

| Emotion | Train | Validation | Test |
|---|---:|---:|---:|
| Anger | 1,564 | 195 | 198 |
| Fear | 594 | 90 | 78 |
| Joy | 1,443 | 172 | 161 |
| Sadness | 1,322 | 143 | 156 |
| Disgust | 790 | 97 | 123 |

## Files

- `train.csv`: Training dataset
- `dev.csv`: Validation dataset
- `test.csv`: Test dataset
- `emotion_map.json`: Emotion label mapping

## Text Representations

- `text`: Original text.
- `clean_text`: Basic preprocessing with whitespace normalization.
- `enhanced_text`: Enhanced preprocessing, including contraction expansion, apostrophe normalization, emoji and emoticon conversion, repeated-character normalization, and special-token replacement.

## Experimental Protocol

Training data was used for model fitting. Validation data was used for hyperparameter selection and decision threshold optimization. Test data was used for final performance evaluation.

Baseline test results were observed before subsequent optimization experiments, which limits strict test-set independence.

## Original Dataset

Demszky et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions.

https://github.com/google-research/google-research/tree/master/goemotions
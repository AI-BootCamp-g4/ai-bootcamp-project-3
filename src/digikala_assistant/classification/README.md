# Recommendation status classifier (Part 3)

Predicts whether a Digikala comment recommends the product (`recommended`), advises against it (`not_recommended`), or is mixed or neutral (`no_idea`). It returns the label and calibrated probabilities for all three classes.

## Model

FaBERT (`sbunlp/fabert`) fine-tuned on 1.1M balanced comments.

| Model | Test Macro F1 |
|---|---|
| FaBERT, 1.1M comments (this module) | 0.7565 |
| FaBERT, 300k comments | 0.7471 |
| Star rating only, no text | 0.7299 |
| TF-IDF + logistic regression | 0.7102 |

Training and evaluation details are in the notebooks under `notebooks/`.

## Weights

The weights (about 500 MB) are not in the repo. Download `final_config.json` and the `fabert_big/` folder from [this Drive folder](https://drive.google.com/drive/folders/10OQQCOlgxjEnNjJeNh0WoCQ_nZ4-yiJ5?usp=sharing) into one folder. Pass that folder as `model_dir`, or set `DIGIKALA_RECO_MODEL_DIR`.

## Usage

```
pip install torch transformers numpy
```

```python
from digikala_assistant.classification import predict_recommendation

predict_recommendation('جنسش عالیه', model_dir='models')
```

The result looks like `{'label': ..., 'confidence': ..., 'probs': {...}, 'text': ...}`. You can also pass a dict with `title`, `body`, `advantages` and `disadvantages`, or a list of comments.

## Notes

- Text is cleaned exactly the same way as in notebook 1.
- Repeated texts are cached.
- When confidence was above 0.97, the model was right 99% of the time on test. At 0.7 or below it was right about 52% of the time, so those are better shown as "mixed".
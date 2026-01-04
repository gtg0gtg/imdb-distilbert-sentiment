# IMDB Sentiment Analysis – DistilBERT

End-to-end NLP project: fine-tuning **DistilBERT** on the **IMDB** dataset for binary sentiment classification (**POSITIVE / NEGATIVE**).

✅ Hugging Face model:
https://huggingface.co/qusai00/distilbert-imdb-sentiment

---

## What’s inside

- Loading and preprocessing IMDB data
- Tokenization using DistilBERT tokenizer
- Fine-tuning with Hugging Face Trainer
- Evaluation with Accuracy and F1-score
- Inference using the Transformers pipeline

---

## Quick Inference (from Hugging Face)

```python
from transformers import pipeline

clf = pipeline("text-classification", model="qusai00/distilbert-imdb-sentiment")

print(clf("This movie was amazing and emotional."))
print(clf("Worst movie ever, boring and pointless."))

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

# 1. Load Data (Modern Parquet version we verified)
print("Loading data...")
dataset = load_dataset("gtfintechlab/financial_phrasebank_sentences_allagree", "5768", split="train")
df = dataset.to_pandas()

# 2. Setup Model & Tokenizer
print("Loading FinBERT into memory...")
model_name = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval() # Set to evaluation mode

# 3. Prepare a small batch (Top 10 sentences)
small_df = df.head(10).copy()
sentences = small_df['sentence'].tolist()

print(f"Analyzing {len(sentences)} sentences...")

# 4. Batch Prediction Logic
# We process everything in one 'mathematical block' to save RAM
inputs = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

# FinBERT mapping: 0:positive, 1:negative, 2:neutral
target_set = ['positive', 'negative', 'neutral']
predictions = [target_set[i] for i in torch.argmax(probs, dim=-1)]

# 5. Show Results
small_df['finbert_pred'] = predictions
small_df['human_label'] = small_df['label'].map({0: 'negative', 1: 'neutral', 2: 'positive'})

print("\n--- RESULTS ---")
print(small_df[['sentence', 'human_label', 'finbert_pred']])
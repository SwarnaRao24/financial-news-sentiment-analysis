import torch
import faiss
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

# 1. Loading Data
print("Loading financial news...")
dataset = load_dataset("gtfintechlab/financial_phrasebank_sentences_allagree", "5768", split="train")
df = dataset.to_pandas()

# 2. Setting up FinBERT for Embeddings (Using the base model layers)
model_name = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)


def get_embeddings(text_list, batch_size=32):
    all_embeddings = []
    print(f"Generating embeddings for {len(text_list)} sentences...")

    for i in range(0, len(text_list), batch_size):
        batch = text_list[i: i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)

        with torch.no_grad():
            outputs = model(**inputs)
            # Mean pooling
            batch_embeddings = outputs.last_hidden_state.mean(dim=1)
            all_embeddings.append(batch_embeddings.numpy())

        # Optional: Print progress every few batches
        if i % (batch_size * 5) == 0:
            print(f"Processed {i}/{len(text_list)} sentences...")

    return np.vstack(all_embeddings)

# 3. Creating the Index (The Memory)
print("Creating vector index...")
sub_df = df.copy()
vectors = get_embeddings(sub_df['sentence'].tolist())

# Convert to float32 and Normalize first
vectors_final = vectors.astype('float32')
faiss.normalize_L2(vectors_final)

# Define the index dimension (768)
dimension = vectors_final.shape[1]

# Create the index and add the ALREADY normalized vectors
index = faiss.IndexFlatL2(dimension)
index.add(vectors_final)

print("Index built successfully with normalized vectors!")

# 4. Performing a Semantic Search
print("\n" + "=" * 50)
print("FINANCE SEMANTIC SEARCH ENGINE READY")
print("Type 'exit' to quit.")
print("=" * 50)

while True:
    user_query = input("\nEnter your search query: ")

    if user_query.lower() == 'exit':
        print("Goodbye!")
        break

    # Generate and Normalize embedding for the user query
    query_vector = get_embeddings([user_query]).astype('float32')
    faiss.normalize_L2(query_vector)

    # Search the FAISS index
    distances, indices = index.search(query_vector, k=3)

    print(f"\n--- TOP MATCHES FOR: '{user_query}' ---")
    for i, idx in enumerate(indices[0]):
        sentence = sub_df.iloc[idx]['sentence']
        label = sub_df.iloc[idx]['label']

        # Calculate Match % based on Normalized L2 distance
        similarity = (1 - (distances[0][i] / 2)) * 100
        sentiment = {0: 'negative', 1: 'neutral', 2: 'positive'}.get(label, "unknown")

        # One clean, professional output line
        print(f"{i + 1}. [Match: {similarity:.2f}%] [{sentiment.upper()}] {sentence}")
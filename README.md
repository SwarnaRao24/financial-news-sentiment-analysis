# Financial news sentiment analysis: finbert-faiss-sentiment-search

**A High-Performance NLP Pipeline for Financial Sentiment Analysis and Contextual Retrieval.**

---

## The Mission
Financial markets move on nuance. Standard keyword search fails to connect "market jitters" with "stock volatility." **FinSense** bridges this gap using **FinBERT** to understand the semantic "soul" of financial text and **FAISS** for high-speed vector retrieval.

## The Tech Stack
- **Model:** [Hugging Face FinBERT](https://huggingface.co/ProsusAI/finbert) (Optimized for financial corpus)
- **Vector Engine:** [Meta FAISS](https://github.com/facebookresearch/faiss) (C++ optimized similarity search)
- **Data:** [Financial PhraseBank](https://huggingface.co/datasets/gtfintechlab/financial_phrasebank_sentences_allagree)
- **Core Libs:** PyTorch, Pandas, NumPy, Datasets

---

## Key Features & Technical Implementation

### 1. Contextual Sentiment Analysis
Utilizes a Transformer-based architecture to classify sentiment. Unlike generic models, FinBERT is pre-trained on financial news, allowing it to correctly identify negative sentiment in nuanced phrases like *"operating margins dropped by 1.8%."*

### 2. Semantic Memory via FAISS
Instead of basic text matching, this project converts headlines into **768-dimension vectors**.
- **Vector Normalization:** Implemented `L2 Normalization` to transform Euclidean distance into **Cosine Similarity**, providing more intuitive "Match %" scores.
- **Efficient Memory Management:** Built a **Mini-Batch Processing** pipeline to generate embeddings without overwhelming system RAM, ensuring stability on local hardware.

### 3. Interactive Search Engine
Features a real-time CLI tool that allows users to query the entire dataset semantically.
- *Example:* A query for "operational downsizing" successfully retrieves news regarding "decreased sales" and "lowered estimates," even without keyword overlaps.

---

## Performance Benchmark
| Feature | Implementation | Outcome |
| :--- | :--- | :--- |
| **Search Logic** | Cosine Similarity | Context-aware ranking |
| **Retrieval Speed** | FAISS IndexFlatL2 | Sub-1ms response time |
| **Memory Handling** | Batch Generation | Stable CPU-only inference |

---

## Installation & Usage
1. **Clone & Setup:**
   ```bash
   conda create -n fin_nlp python=3.10
   conda activate fin_nlp
   pip install -r requirements.txt

---

## Roadmap: 
- [ ] **Databricks Migration:** Move the local FAISS index to a Databricks environment to handle larger-scale financial datasets.
- [ ] **Medallion Architecture Implementation:** 
  - **Bronze:** Raw ingestion of Canadian Government Open Data.
  - **Silver:** Cleaned and transformed tables using PySpark.
  - **Gold:** Aggregated business-level data for the sentiment search engine.
- [ ] **Delta Lake Integration:** Implement ACID transactions and schema enforcement for reliable data versioning.
---
**Developer:** Swarna Rao  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/swarnamukhi-chintalapudi)

**Focus:** Data Science | AI Strategy | Finance
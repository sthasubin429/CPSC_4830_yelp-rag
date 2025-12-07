# Yelp RAG System

A Retrieval-Augmented Generation (RAG) system built on the Yelp dataset to help business owners gain actionable insights from customer reviews.

## Overview

This system processes ~6.9 million Yelp reviews to enable natural language queries about business performance, customer sentiment, and success factors.

**Example queries:**

- "What makes Italian restaurants in Philadelphia successful?"
- "Common complaints about poorly rated hotels?"
- "What do customers value most in coffee shops?"

## Data Source

This project uses the [Yelp Open Dataset](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset) from Kaggle.

### Setup

1. Download the dataset from Kaggle
2. Extract the JSON files to the `archive/` folder:
   ```
   archive/
   ├── yelp_academic_dataset_review.json
   ├── yelp_academic_dataset_business.json
   ├── yelp_academic_dataset_user.json
   ├── yelp_academic_dataset_tip.json
   └── yelp_academic_dataset_checkin.json
   ```

### Creating Smaller Samples

The full dataset (~6.9M reviews) is large. Use the sampling script to create a manageable subset:

```bash e
# Sample 10% of the data
python sample_yelp_data.py --percent 10

# Sample 1% (recommended for development)
python sample_yelp_data.py --percent 1

# Sample without tips and check-ins
python sample_yelp_data.py --percent 5 --no-tips --no-checkins

# Custom output directory
python sample_yelp_data.py --percent 1 --output-dir data/sampled
```

- Use 1% sample (~70K reviews) for faster runs.

## Pipeline

```
Raw Data → EDA → Cleaning → Feature Engineering → Sentiment Analysis → Topic Modeling → Embeddings → Vector Store → RAG → LLM
```

## Tech Stack

| Component     | Technology                                       |
| ------------- | ------------------------------------------------ |
| Embeddings    | sentence-transformers/all-MiniLM-L6-v2           |
| Sentiment     | nlptown/bert-base-multilingual-uncased-sentiment |
| Topics        | BERTopic (UMAP + HDBSCAN)                        |
| Vector DB     | FAISS                                            |
| LLM           | Ollama (DeepSeek-R1)                             |
| Orchestration | LlamaIndex                                       |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama & Pull Model

```bash
# Install Ollama from https://ollama.ai
ollama pull deepseek-r1:latest
```

### 3. Run Preprocessing

Run `src/yelp_rag_preprocessing.ipynb` to process raw data.

### 4. Run RAG Setup

Run `src/yelp_rag_main.ipynb` to generate embeddings and create vector store.

### 5. Start Interactive Chat

```bash
python src/orchestration_main.py --interactive
```

With location filter:

```bash
python src/orchestration_main.py --city Philadelphia --interactive
```

## Project Structure

```
├── src/
│   ├── EDA Yelp.ipynb                # Exploratory data analysis
│   ├── yelp_rag_preprocessing.ipynb  # Data cleaning & enrichment
│   ├── yelp_rag_main.ipynb           # Embeddings & vector store
│   └── orchestration_main.py         # LLM orchestration
├── data/
│   └── cleaned_sampled_1pct/         # Processed data
├── .env                              # Configuration (sample percentage)
└── README.md
```

### Main Files

The following are the primary source files:

| File | Description |
| ---- | ----------- |
| `src/EDA Yelp.ipynb` | Exploratory data analysis and visualization |
| `src/yelp_rag_preprocessing.ipynb` | Data cleaning, feature engineering, sentiment analysis |
| `src/yelp_rag_main.ipynb` | Embeddings generation and vector store creation |
| `src/orchestration_main.py` | RAG pipeline and LLM orchestration |

> **Note:** Other notebooks in `src/` are copies configured for different sample percentages. 
> Use the `.env` file to adjust the sample percentage instead of modifying these copies.

## Dataset

Using 1% sample of Yelp dataset:

- ~70K reviews
- ~37K businesses
- ~61K users

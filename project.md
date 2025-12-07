# Yelp RAG System - Comprehensive Project Explanation

This document provides a detailed explanation of all components in the Yelp RAG (Retrieval-Augmented Generation) system for your CPSC 4830 course.

Raw Data → EDA → Cleaning → Feature Engineering → Sentiment Analysis → Topic Modeling → Embeddings → Vector Store → RAG → LLM

---

## Overall Objective

The project builds a **Retrieval-Augmented Generation (RAG) system** using the Yelp dataset (~6.9 million reviews, 150,000+ businesses) to help business owners gain **actionable insights** on how to make their businesses successful.

### Key Goals:
1. Analyze customer sentiment and feedback patterns
2. Identify success factors for highly-rated businesses
3. Extract common complaints and areas for improvement
4. Provide personalized, actionable recommendations
5. Enable natural language queries about business performance

---

## Data Sampling Strategy

### Why Sampling Was Necessary

The full Yelp dataset is massive:
- **~6.9 million reviews**
- **~150,000 businesses**
- Processing all data was computationally infeasible

### Sampling Percentages Used
We created samples at multiple percentages to balance processing time vs. data richness:

| Sample Size | Approximate Reviews | Use Case |
|-------------|---------------------|----------|
| **1%** | ~69,740 | Quick development, testing, demos |
| **2%** | ~139,000 | Light experiments |
| **3%** | ~208,000 | Medium experiments |
| **5%** | ~347,000 | Larger experiments |
| **10%** | ~694,000 | Near-production quality |

### Processing Time Reality

**Critical bottleneck: Topic Modeling with BERTopic**

Even with 10% of the data (~694K reviews), training took approximately **1 full day**. The bottleneck was:
- **BERTopic training is single-threaded** - HDBSCAN clustering cannot be easily parallelized
- Each review needs to be embedded, reduced via UMAP, then clustered
- Memory constraints on consumer hardware

This is why we primarily developed and tested on the **1% sample** (fast iteration) and only ran the full pipeline on larger samples for final evaluation.

---

## Complete Pipeline Architecture

```
Raw Yelp Data → Data Cleaning → Feature Engineering → Sentiment Analysis → Topic Modeling → Data Enrichment → Embedding Generation → Vector Store (FAISS) → RAG System → LLM Orchestration (Ollama)
```

---

## Step-by-Step Component Breakdown

### Step 1: Data Cleaning (`yelp_rag_preprocessing.ipynb`)

**Purpose:** Remove noise and ensure data quality before any ML processing.

#### 1.1 Review Cleaning (`ReviewCleaner` class)

**What it does:**
- **Encoding fixes:** Normalizes unicode characters (e.g., `café` → `cafe`), removes non-ASCII artifacts using `unicodedata.normalize('NFKD', text)`
- **Text normalization:** Removes excessive punctuation, special characters, normalizes whitespace
- **Contraction expansion:** Expands contractions for better NLP processing:
  - `"don't"` → `"do not"`
  - `"can't"` → `"cannot"`
  - `"I'm"` → `"I am"`
- **Minimum word filter:** Removes reviews with fewer than 10 words (configurable via `MIN_REVIEW_WORDS`)
- **Deduplication:** Tracks review IDs and text hashes using Python `set()` to remove duplicates

**Key Code Pattern:**
```python
def clean_review(self, review: Dict) -> Optional[Dict]:
    # Check for duplicate ID
    if review_id in self.seen_review_ids:
        return None  # Filter out

    # Clean text
    text = self._fix_encoding(text)
    text = self._normalize_text(text)

    # Check minimum length
    if len(text.split()) < self.min_words:
        return None

    return cleaned_review
```

#### 1.2 Business Cleaning (`BusinessCleaner` class)

**What it does:**
- **Closed business filter:** Removes businesses where `is_open=0`
- **Location validation:** Validates lat/long ranges (-90 to 90, -180 to 180) and city/state data
- **Category standardization:** Maps variations to standard names:
  - `"restaurant"` → `"Restaurants"`
  - `"beauty & spas"` → `"Beauty & Spas"`
- **Attribute cleaning:** Converts string booleans `"true"/"false"` to actual Python booleans
- **Hours validation:** Validates time format `HH:MM-HH:MM`

**Why This Matters for RAG:**
Clean, standardized text produces better embeddings. If reviews contain garbage characters or duplicates, the embeddings will be polluted and retrieval quality suffers.

---

### Step 2: Feature Engineering (`yelp_rag_preprocessing.ipynb`)

**Purpose:** Create derived features that enrich the data with contextual information.

#### Review-level Features:
| Feature | Description |
|---------|-------------|
| `word_count` | Number of words in review text |
| `char_count` | Character count |
| `sentiment_category` | "positive" (4-5 stars), "neutral" (3 stars), "negative" (1-2 stars) |
| `year`, `month`, `day_of_week` | Temporal features from review date |

#### Business-level Aggregations:
| Feature | Description |
|---------|-------------|
| `calc_avg_stars` | Average rating from sampled reviews |
| `calc_review_count` | Number of reviews in sample |
| `rating_std_dev` | Rating variance (consistency indicator) |
| `stars_1_count` to `stars_5_count` | Rating distribution breakdown |
| `days_since_open` | Estimated business age |

#### User-level Features:
| Feature | Description |
|---------|-------------|
| `sample_avg_stars` | User's average rating tendency |
| `sample_review_count` | Reviews in sample |
| `account_age_days` | Account tenure |
| `elite_years_count` | Number of elite years |

**Why This Matters for RAG:**
These features become **metadata** that enables sophisticated filtering in queries like:
- "Show me only 5-star reviews from the past year"
- "Find reviews from elite users"

---

### Step 3: Sentiment Analysis (`yelp_rag_preprocessing.ipynb`)

**Purpose:** Determine emotional tone of each review independent of star rating.

**Model Used:** `nlptown/bert-base-multilingual-uncased-sentiment`
- A BERT-based model fine-tuned for predicting 1-5 star ratings from text
- Handles multiple languages

**Processing Flow:**
1. Auto-detect device: CUDA → MPS (Apple Silicon) → CPU
2. Process reviews in batches (memory-efficient)
3. Generate probability distributions for each star rating

**Output Fields:**
| Field | Description |
|-------|-------------|
| `sentiment_score` | Predicted 1-5 star rating |
| `sentiment_label` | "positive", "neutral", or "negative" |
| `sentiment_probabilities` | Full probability distribution [p1, p2, p3, p4, p5] |
| `sentiment_confidence` | Max probability (confidence in prediction) |

**Why Sentiment ≠ Star Rating:**
- A review might say "The food was terrible but I'm giving 5 stars because the owner apologized"
- Star rating = 5, but sentiment = negative
- This discrepancy is valuable for analysis

**Why This Matters for RAG:**
- Filter results by sentiment ("show negative feedback only")
- Weight results by confidence
- Enable nuanced queries like "what do satisfied customers say about pizza?"

---

### Step 4: Topic Modeling (`yelp_rag_preprocessing.ipynb`)

**Purpose:** Automatically discover and label themes/topics within reviews.

**Technology: BERTopic Pipeline**

```
Review Text → Sentence Embeddings → UMAP Dimensionality Reduction → HDBSCAN Clustering → Topic Labels
```

**Components:**

1. **Embedding Model:** `all-MiniLM-L6-v2`
   - Generates 384-dimensional semantic embeddings
   - Fast and efficient

2. **UMAP (Uniform Manifold Approximation and Projection):**
   - Reduces 384 dimensions → 5 dimensions
   - Preserves local and global structure
   - Parameters: `n_neighbors=15`

3. **HDBSCAN (Hierarchical Density-Based Spatial Clustering):**
   - Identifies clusters of semantically similar reviews
   - Doesn't require specifying number of clusters
   - `min_topic_size=10` (minimum reviews per topic)

4. **CountVectorizer:**
   - Extracts representative keywords for each topic
   - Uses unigrams and bigrams: `ngram_range=(1, 2)`

**Output Fields:**
| Field | Description |
|-------|-------------|
| `topic` | Topic ID (-1 for outliers) |
| `topic_probability` | Confidence in topic assignment |
| `topic_label` | Human-readable label (e.g., "pizza / crust / pizzas") |
| `topic_keywords` | Top 10 keywords for the topic |

**Example Topics Discovered:**
- Topic 0: "pizza / crust / pizzas" (pizza restaurants)
- Topic 1: "sushi / roll / rolls" (Japanese restaurants)
- Topic 2: "burger / burgers / fries" (burger joints)
- Topic 3: "hotel / room / stay" (hospitality)

**Why This Matters for RAG:**
Topics enable **semantic grouping** beyond keyword matching. Query "what do people say about service?" and the system understands which reviews discuss service-related topics, even if they don't use the exact word "service."

---

### Step 5: Data Enrichment (`yelp_rag_preprocessing.ipynb`)

**Purpose:** Merge all processed data into a single comprehensive dataset.

**Merging Process:**
1. Load the most processed version of reviews (topics > sentiment > features > cleaned)
2. Merge business information (name, location, categories, ratings)
3. Merge user information (name, review count, elite status)
4. Create comprehensive metadata dictionary

**Final Metadata Structure:**
```json
{
  "review_id": "abc123",
  "business_id": "xyz789",
  "user_id": "user456",
  "text": "Amazing pizza...",
  "business_name": "Joe's Pizza",
  "city": "Philadelphia",
  "state": "PA",
  "business_categories": "Pizza, Italian",
  "stars": 5,
  "sentiment_label": "positive",
  "sentiment_score": 5,
  "sentiment_confidence": 0.92,
  "topic_label": "pizza / crust / pizzas",
  "topic_keywords": ["pizza", "crust", ...]
}
```

**Output:** `enriched_reviews.json` (~69,740 reviews in 1% sample)

**Why This Matters for RAG:**
The enriched metadata travels with each vector in the store, enabling:
1. Rich, contextual results
2. Complex multi-attribute filtering
3. Source attribution in responses

---

### Step 6: Embedding Generation (`yelp_rag_main.ipynb` - `EmbeddingPipeline` class)

**Purpose:** Convert enriched review text into dense vector representations.

**Model:** `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: 384
- Size: 22MB
- Speed: Very fast (optimized for production)

**Text Preparation (Enriched Context):**
```
{review_text} | Business: {name} | Categories: {categories} | Location: {city}, {state} | Topic: {topic_label}
```

This concatenation helps the embedding capture business context, not just review content.

**Key Code:**
```python
def _prepare_texts(self, df):
    texts = []
    for row in df.iterrows():
        text_parts = [row["text"]]
        text_parts.append(f"Business: {row['business_name']}")
        text_parts.append(f"Categories: {row['business_categories']}")
        text_parts.append(f"Location: {row['city']}, {row['state']}")
        text_parts.append(f"Topic: {row['topic_label']}")
        combined_text = " | ".join(text_parts)
        texts.append(combined_text)
    return texts
```

**Processing:**
- Auto-detects device (CUDA/MPS/CPU)
- Processes in batches (default 64)
- Normalizes embeddings for cosine similarity

**Why This Matters for RAG:**
Embeddings are the **core of semantic retrieval**. When a user asks "best pizza in Philadelphia", the query is embedded with the same model, and similar review embeddings are retrieved based on cosine similarity.

---

### Step 7: Vector Store (`yelp_rag_main.ipynb` - `VectorStoreManager` class)

**Purpose:** Store, index, and efficiently search embedding vectors.

**Technology: FAISS (Facebook AI Similarity Search)**

**Index Types Available:**
| Type | Description | Speed | Accuracy |
|------|-------------|-------|----------|
| `Flat` | Exact search (brute force) | Slower | 100% accurate |
| `IVF` | Inverted file index | Faster | Approximate |
| `HNSW` | Hierarchical Navigable Small World | Very fast | Approximate |

**Default:** `Flat` index for stability on Mac

**Key Operations:**

1. **Create Index:**
```python
def create_index(self, embeddings, metadata, index_type="Flat"):
    embeddings_array = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings_array)  # For cosine similarity
    self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product
    self.index.add(embeddings_array)
```

2. **Search:**
```python
def search(self, query_embedding, top_k=5, filters=None):
    faiss.normalize_L2(query_array)
    distances, indices = self.index.search(query_array, search_k)
    # Apply metadata filters
    return results
```

3. **Save/Load:** Persists to `faiss.index` and `metadata.pkl`

**Mac-Specific Fix:**
```python
if platform.system() == "Darwin":
    os.environ["OMP_NUM_THREADS"] = "1"  # Prevents segfaults
```

**Why This Matters for RAG:**
The vector store is the **retrieval engine**. It answers: "Given this query, which reviews are most semantically similar?"

---

### Step 8: RAG System (`yelp_rag_main.ipynb` - `YelpRAGSystem` class)

**Purpose:** High-level interface for semantic search and recommendations.

**Search Methods:**

1. **`search(query, top_k, filters)`** - Basic semantic search
2. **`recommend(query, top_k, min_rating)`** - Aggregates results by business
3. **`search_by_business(business_name)`** - Reviews for a specific business
4. **`search_by_topic(topic_label)`** - Reviews matching a topic
5. **`get_similar_reviews(review_id)`** - Find similar reviews

**Recommendation Logic:**
```python
def recommend(self, query, top_k=5, min_rating=4.0):
    # Get more results for aggregation
    results = self.search(query, top_k=top_k * 3)

    # Filter by rating
    filtered = [r for r in results if r["stars"] >= min_rating]

    # Aggregate by business
    business_scores = {}
    for result in filtered:
        business_name = result["business_name"]
        if business_name not in business_scores:
            business_scores[business_name] = {...}
        business_scores[business_name]["reviews"].append(result)

    # Calculate average scores and return top-k
```

**Why This Matters for RAG:**
This is the **"R" (Retrieval)** in RAG. It finds relevant context that will be passed to the LLM for generation.

---

### Step 9: LLM Orchestration (`orchestration_main.py`)

**Purpose:** Integrate retrieval with LLM for complete RAG experience.

---

#### Why Ollama Over Local HuggingFace Models

**Initial Approach: Local HuggingFace Models**

We initially attempted to use local HuggingFace models directly (e.g., LLaMA, Mistral) loaded via `transformers` library.

**Problems Encountered:**
1. **Slow Inference:** Loading 7B+ parameter models and running inference was extremely slow on consumer hardware without dedicated GPU
2. **Context Length Limits:** Many models had 2048 or 4096 token limits, which was insufficient for RAG where we need to include:
   - System prompt (~100 tokens)
   - Retrieved context (10 reviews × ~200 tokens = ~2000 tokens)
   - User query (~50 tokens)
   - Response generation headroom

**Solution: Ollama**

Ollama provides:
- **Optimized inference:** Uses llama.cpp under the hood with quantization (4-bit, 8-bit)
- **Better context handling:** DeepSeek-R1 supports 8192 context window
- **Simple API:** REST API makes integration with LlamaIndex straightforward
- **Model management:** Easy to download and switch between models

---

**Technology Stack:**
- **LlamaIndex:** Orchestration framework
- **Ollama:** Local LLM server (optimized inference)
- **Models:** DeepSeek-LLM 7B or DeepSeek-R1 7.6B

**Configuration Class (`OrchestrationConfig`):**
```python
class OrchestrationConfig:
    def __init__(self, model_preset="deepseek-r1"):
        self.enriched_data_path = project_root / f"data/{DATA_FOLDER_NAME}/enriched/enriched_reviews.json"
        self.persist_dir = project_root / f"data/{DATA_FOLDER_NAME}/llama_index_storage_ollama"
        self.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.similarity_top_k = 10
        self.chunk_size = 1024
        self.chunk_overlap = 128
```

**Model Presets:**
| Model | Context Window | Max Tokens | Description |
|-------|---------------|------------|-------------|
| `deepseek-llm` | 4096 | 2048 | DeepSeek LLM 7B |
| `deepseek-r1` | 8192 | 4096 | DeepSeek R1 7.6B |

**System Prompt:**
```
You are an expert restaurant review analyst with extensive experience reviewing
multiple restaurants across various cuisines and locations. You have deep knowledge
of food quality, service standards, ambiance, and customer experience...
```

**Document Loading (`load_documents` function):**
```python
def load_documents(config):
    documents = []
    for review_data in file:
        # Enrich text with context
        enriched_text = f"{text}\n\nBusiness: {business_name}\nLocation: {city}, {state}\nCategories: {categories}"

        # Create metadata
        metadata = {
            "review_id": ...,
            "business_name": ...,
            "sentiment_label": ...,
            "topic_label": ...,
        }

        doc = Document(text=enriched_text, metadata=metadata)
        documents.append(doc)
    return documents
```

**Location Filtering:**
```python
def create_filtered_query_engine(index, config, llm, location_filter):
    if location_filter:
        filter_list = [ExactMatchFilter(key=key, value=value)
                       for key, value in location_filter.items()]
        metadata_filters = MetadataFilters(filters=filter_list)
        query_engine = index.as_query_engine(filters=metadata_filters, ...)
```

**Interactive CLI Commands:**
| Command | Description |
|---------|-------------|
| `/query <question>` | One-off question |
| `/chat <message>` | Conversational chat with history |
| `/reset` | Reset chat history |
| `/model <name>` | Switch between models |
| `/location <city,state>` | Set location filter |
| `/location clear` | Clear location filter |

**Main Flow (`main` function):**
```python
def main(model_preset, location_filter):
    # 1. Create configuration
    config = OrchestrationConfig(model_preset=model_preset)

    # 2. Initialize embedding model and LLM
    embed_model = HuggingFaceEmbedding(model_name=config.embedding_model)
    llm = Ollama(model=config.llm_model, base_url=config.ollama_base_url)

    # 3. Load or create index
    if config.persist_dir.exists():
        index = load_index_from_storage(storage_context)
    else:
        documents = load_documents(config)
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist()

    # 4. Create query and chat engines
    query_engine = create_filtered_query_engine(index, config, llm, location_filter)
    chat_engine = create_filtered_chat_engine(index, config, llm, location_filter)

    return config, index, query_engine, chat_engine, llm
```

---

## Technology Stack Summary

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Sentiment Model | nlptown/bert-base-multilingual-uncased-sentiment |
| Topic Modeling | BERTopic (UMAP + HDBSCAN) |
| Vector Database | FAISS |
| LLM | Ollama (DeepSeek-LLM, DeepSeek-R1) |
| Orchestration | LlamaIndex |
| Data Processing | pandas, numpy |
| ML Framework | PyTorch, HuggingFace Transformers |

---

## Dataset Statistics (1% Sample)

| Metric | Value |
|--------|-------|
| Total Reviews | 69,740 |
| Unique Businesses | 36,865 |
| Unique Users | 60,892 |
| Date Range | 2005-03-08 to 2022-01-19 |
| Embedding Dimension | 384 |
| Topics Discovered | 100+ |

---

## Sample Queries You Can Answer

1. "What makes Italian restaurants in Philadelphia successful?"
2. "Common complaints about poorly rated hotels?"
3. "How do 5-star coffee shops differ from 3-star ones?"
4. "What do customers value most in hair salons?"
5. "Why do restaurants get 1-star reviews?"
6. "What are quick wins to improve restaurant ratings?"

---

## Technology Choice Decisions (With Comparisons)

### 1. Why RAG over Fine-tuning?

| Approach | Pros | Cons |
|----------|------|------|
| **RAG (Chosen)** | No training cost, can update data instantly, can cite sources, filter context | Requires vector store infrastructure |
| **Fine-tuning** | Model "knows" the data, faster inference | Expensive, data goes stale, can't cite sources |

**Our Decision:** RAG was clearly better because:
- Business data changes constantly (new reviews)
- We needed to cite specific reviews in responses
- Fine-tuning a 7B model would require significant GPU resources

---

### 2. FAISS Index Type: Flat vs IVF vs HNSW

| Index Type | Speed | Accuracy | Memory | Our Experience |
|------------|-------|----------|--------|----------------|
| **Flat (Chosen)** | O(n) - slower | 100% exact | Low | Stable on macOS |
| **IVF** | O(√n) - faster | ~95-99% | Medium | Caused crashes on Mac |
| **HNSW** | O(log n) - fastest | ~95-99% | High | Stability issues on Mac |

**Our Decision:** We chose **Flat index** because:
1. **Mac Stability:** IVF and HNSW caused segmentation faults on macOS due to OpenMP threading issues
2. **Dataset Size:** With 1% sample (~70K vectors), Flat search is fast enough (milliseconds)
3. **Accuracy Priority:** For a demo/educational project, 100% accurate results are more important than speed

**When to use IVF/HNSW:** If we scaled to millions of vectors on Linux with CUDA, we would switch to IVF or HNSW.

---

### 3. BERTopic vs LDA (Latent Dirichlet Allocation)

| Aspect | BERTopic | LDA |
|--------|----------|-----|
| **Approach** | Neural embeddings + clustering | Bag-of-words + probabilistic |
| **Semantic Understanding** | Understands meaning | Only counts word co-occurrence |
| **Short Text** | Works well | Struggles (not enough words) |
| **Number of Topics** | Auto-determined | Must specify upfront |
| **Labels** | Auto-generated readable labels | Manual interpretation needed |

**Example of the Difference:**

Consider these two reviews:
- "The pasta was excellent, perfectly al dente"
- "Great noodles, cooked just right"

**LDA:** Might put these in different topics (different words: "pasta" vs "noodles", "al dente" vs "cooked")

**BERTopic:** Understands both are about well-prepared pasta/noodles → same topic

**Our Decision:** BERTopic was essential because:
- Reviews are short text (average ~50-100 words)
- We needed **semantic understanding** to group reviews by meaning, not just keywords
- Auto-generated labels ("pizza / crust / pizzas") are immediately useful

**Trade-off:** BERTopic is much slower than LDA (single-threaded HDBSCAN was our bottleneck).

---

### 4. Embedding Model: all-MiniLM-L6-v2 vs Alternatives

| Model | Dimensions | Size | Speed | Quality |
|-------|------------|------|-------|---------|
| **all-MiniLM-L6-v2 (Chosen)** | 384 | 22MB | Very Fast | Good |
| all-mpnet-base-v2 | 768 | 420MB | Medium | Better |
| text-embedding-ada-002 (OpenAI) | 1536 | API | Fast | Best |
| all-MiniLM-L12-v2 | 384 | 33MB | Fast | Good+ |

**Our Decision:** all-MiniLM-L6-v2 because:
1. **Speed:** 3-5x faster than larger models (important for 70K+ embeddings)
2. **Size:** Small enough to load on any machine
3. **Quality:** Good enough for our use case (restaurant reviews are not highly technical)
4. **Consistency:** Same model used in BERTopic, so embeddings are compatible

---

### 5. Sentiment Model: nlptown/bert-base-multilingual-uncased-sentiment

**Why this specific model?**
- Pre-trained specifically for **1-5 star sentiment** (matches Yelp's rating system)
- **Multilingual:** Some Yelp reviews contain non-English text
- Fine-tuned on product/service reviews (similar domain to Yelp)

**Alternative Considered:** VADER (rule-based)
- Faster but less accurate
- Doesn't give star predictions
- Struggles with sarcasm and context

---

### 6. Ollama vs OpenAI API vs Local HuggingFace

| Option | Cost | Speed | Privacy | Context Length |
|--------|------|-------|---------|----------------|
| **Ollama (Chosen)** | Free | Good | Full | 8192 tokens |
| OpenAI API | $$$$ | Fast | Data sent to cloud | 128K tokens |
| Local HuggingFace | Free | Slow | Full | Limited (2-4K) |

**Our Experience with Local HuggingFace:**
- Tried loading models directly with `transformers`
- **Problems:** Slow inference (10+ seconds per response), context length too short for RAG
- Loading a 7B model took ~30 seconds, inference was painful

**Why Ollama Won:**
- Uses **llama.cpp** with optimized quantization (4-bit models run fast)
- **DeepSeek-R1** has 8192 token context window (enough for RAG)
- Simple REST API integrates cleanly with LlamaIndex
- Can run multiple models and switch easily

---

### 7. LlamaIndex vs LangChain

| Framework | Pros | Cons |
|-----------|------|------|
| **LlamaIndex (Chosen)** | Purpose-built for RAG, great document handling, built-in persistence | Smaller community |
| LangChain | Larger community, more tutorials, flexible | Complex, over-engineered for pure RAG |

**Our Decision:** LlamaIndex because:
- Specifically designed for RAG pipelines
- Built-in `VectorStoreIndex` with persistence
- Native `ChatEngine` with conversation memory
- Simpler API for our specific use case

---

## Key Concepts to Understand

### 1. Why RAG over Fine-tuning?
- **Cost:** No need to train a model
- **Freshness:** Can update data without retraining
- **Traceability:** Can cite sources
- **Control:** Can filter what context is provided

### 2. Why FAISS for Vector Store?
- Open-source, battle-tested by Meta
- Handles millions of vectors efficiently
- Supports exact and approximate nearest neighbor search
- Easy to persist and load

### 3. Why BERTopic for Topic Modeling?
- Neural approach (uses embeddings, not just word counts like LDA)
- Automatically determines number of topics
- Produces human-readable topic labels
- Handles short texts well

### 4. Why Sentence Transformers for Embeddings?
- Designed specifically for semantic similarity
- Fast inference
- Good quality embeddings for retrieval tasks
- Same model used for both indexing and querying ensures consistency

### 5. Why Local LLM (Ollama)?
- No API costs
- Data privacy (reviews stays local)
- Can run offline
- Controllable response parameters

---

## Concrete Examples for Each Component

### Example 1: Data Cleaning in Action

**Raw Review:**
```
"Donâ€™t go here!!! The food was TERRIBLE!!!
I can't believe they charged $50 for THIS..."
```

**After Cleaning:**
```
"Do not go here. The food was terrible.
I cannot believe they charged $50 for this."
```

**What Changed:**
- `Donâ€™t` → `Do not` (encoding fix + contraction expansion)
- `!!!` → `.` (excessive punctuation normalized)
- `can't` → `cannot` (contraction expansion)
- `THIS...` → `this.` (case normalization, ellipsis cleaned)

---

### Example 2: Sentiment Analysis in Action

**Review:** "The food was mediocre but the service made up for it. Our waiter was fantastic!"

| Star Rating Given | Sentiment Score | Sentiment Label |
|-------------------|-----------------|-----------------|
| 4 stars | 4 (predicted) | positive |

**Why This Matters:** The text sentiment matches the rating, giving us confidence in this review.

**Contrasting Example:**
"I'm giving 5 stars because the owner apologized, but honestly the food was terrible."

| Star Rating Given | Sentiment Score | Sentiment Label |
|-------------------|-----------------|-----------------|
| 5 stars | 2 (predicted) | negative |

**Insight:** This review has a **sentiment-rating mismatch**. The 5-star rating doesn't reflect actual satisfaction. The RAG system can detect and flag these anomalies.

---

### Example 3: Topic Modeling in Action

**Topics Discovered (examples from our dataset):**

| Topic ID | Label | Keywords | Example Reviews |
|----------|-------|----------|-----------------|
| 0 | pizza / crust / pizzas | pizza, crust, slice, toppings, cheese | "Best pizza in town! Thin crust, perfect char." |
| 1 | sushi / roll / fish | sushi, roll, fresh, salmon, tuna | "Amazing sushi! The salmon was incredibly fresh." |
| 2 | hotel / room / stay | hotel, room, clean, bed, stay | "Room was clean and comfortable. Great stay!" |
| 3 | coffee / latte / espresso | coffee, latte, espresso, barista | "Perfect latte art and smooth espresso." |
| -1 | Outlier | - | (Reviews that don't fit any cluster) |

**How Topics Enable Better Search:**

Query: "Where can I get good Italian food?"

Without topics: Matches only reviews containing "Italian"

With topics: Matches reviews in topics like:
- "pizza / crust / pizzas"
- "pasta / sauce / noodles"
- "Italian / restaurant / food"

Even if a review says "Amazing carbonara, perfectly al dente" without the word "Italian", topic modeling connects it.

---

### Example 4: Embedding & Retrieval in Action

**Query:** "Best sushi in San Francisco"

**Query Embedding:** [0.023, -0.156, 0.089, ..., 0.045] (384 dimensions)

**Search Process:**
1. Embed query with all-MiniLM-L6-v2
2. Compare to all 69,740 review embeddings using cosine similarity
3. Return top-10 most similar

**Top Result:**
```
{
  "business_name": "Sushi Palace",
  "city": "San Francisco",
  "similarity_score": 0.89,
  "review_text": "Best sushi I've ever had! Fresh fish, expert chef...",
  "stars": 5,
  "sentiment_label": "positive",
  "topic_label": "sushi / roll / fish"
}
```

---

### Example 5: Complete RAG Flow

**User Query:** "What do customers complain about in Las Vegas hotels?"

**Step 1: Embedding**
Query → [0.012, -0.234, ...] (384-dim vector)

**Step 2: Retrieval**
Find top-10 reviews similar to query, filtered by:
- Location: Las Vegas
- Sentiment: negative
- Topic: hotel-related

**Step 3: Context Assembly**
```
Context for LLM:
---
Review 1 (1 star): "Room was dirty, found hair in the bathtub..."
Review 2 (2 stars): "AC was broken, front desk unhelpful..."
Review 3 (1 star): "Noisy room next to elevator, couldn't sleep..."
...
```

**Step 4: LLM Generation (DeepSeek-R1)**
```
Based on customer reviews in Las Vegas hotels, the most common complaints are:

1. **Cleanliness Issues** - Multiple guests reported finding the rooms dirty,
   with specific mentions of hair in bathtubs and stained linens.

2. **Maintenance Problems** - Broken AC units and malfunctioning appliances
   were frequently mentioned, with slow response from maintenance staff.

3. **Noise** - Rooms near elevators or ice machines had significant noise
   complaints affecting sleep quality.

4. **Unhelpful Staff** - Front desk responsiveness was a recurring theme,
   with guests feeling their concerns weren't taken seriously.
```

---

## Potential Interview Questions & Answers

### Q: Why not just use keyword search instead of embeddings?

**A:** Keyword search fails when:
- User asks "good pasta" but review says "excellent spaghetti" (no keyword match)
- Embeddings understand "pasta" and "spaghetti" are semantically similar
- We get relevant results even without exact word matches

### Q: How does the system handle reviews in the wrong topic?

**A:** BERTopic assigns a `topic_probability` score. Low-confidence assignments (< 0.5) are flagged as outliers (topic = -1). We can filter by confidence or show users the confidence score.

### Q: What if the FAISS index gets too large?

**A:** Three options:
1. Switch from Flat to IVF/HNSW index (trades accuracy for speed)
2. Shard the index by location or category
3. Use a managed vector database (Pinecone, Weaviate)

### Q: Why not use OpenAI's GPT-4 for better responses?

**A:** Trade-offs:
- **Cost:** GPT-4 API costs add up with many queries
- **Privacy:** Sending business reviews to external API
- **Latency:** Network calls add delay
- **Control:** Ollama gives full control over model parameters

For production, a hybrid approach might work: cheap local model for most queries, GPT-4 for complex analysis.

### Q: How would you improve the system?

**A:** Potential improvements:
1. **Re-ranking:** Use a cross-encoder after initial retrieval for better relevance
2. **Query expansion:** Use LLM to expand user query before search
3. **Hybrid search:** Combine semantic (embedding) with keyword (BM25) search
4. **User feedback:** Learn from which results users click/like

---

## Key Files Summary

| File | Purpose |
|------|---------|
| `src/yelp_rag_preprocessing.ipynb` | Steps 1-5: Cleaning → Enrichment |
| `src/yelp_rag_main.ipynb` | Steps 6-8: Embeddings → RAG System |
| `src/orchestration_main.py` | Step 9: LLM Orchestration |

---

## Data Flow Summary

```
sampled_1pct/                          # Raw Yelp data (1% sample)
    ├── yelp_academic_dataset_review.json
    ├── yelp_academic_dataset_business.json
    └── yelp_academic_dataset_user.json
           │
           ▼
data/cleaned_sampled_1pct/             # Cleaned data
    ├── yelp_academic_dataset_review.json
    ├── yelp_academic_dataset_business.json
    │
    ├── features/                      # Feature engineering output
    │   ├── reviews_with_features.json
    │   ├── businesses_with_features.json
    │   └── users_with_features.json
    │
    ├── sentiment/                     # Sentiment analysis output
    │   └── reviews_with_sentiment.json
    │
    ├── topics/                        # Topic modeling output
    │   ├── reviews_with_topics.json
    │   ├── topic_info.csv
    │   ├── topics_detailed.json
    │   └── topic_model/
    │
    ├── enriched/                      # Merged dataset
    │   ├── enriched_reviews.json      # 69,740 enriched reviews
    │   └── dataset_summary.json
    │
    ├── vector_store/                  # FAISS index
    │   ├── faiss.index
    │   ├── metadata.pkl
    │   ├── embeddings.json
    │   └── embedding_metadata.json
    │
    └── llama_index_storage_ollama/    # LlamaIndex persistence
        ├── docstore.json
        ├── index_store.json
        └── default__vector_store.json
```

---

## Running the Pipeline

### 1. Preprocessing (Steps 1-5)

Run `yelp_rag_preprocessing.ipynb` notebook

This runs: Cleaning → Feature Engineering → Sentiment Analysis → Topic Modeling → Data Enrichment

### 2. RAG Setup (Steps 6-8)

Run `yelp_rag_main.ipynb` notebook

This runs: Embedding Generation → Vector Store Creation → RAG System Initialization

### 3. Interactive Query (Step 9)

```bash
# Start interactive chat
python src/orchestration_main.py --interactive

# With location filter
python src/orchestration_main.py --city Philadelphia --interactive

# With different model
python src/orchestration_main.py --model deepseek-r1 --interactive
```

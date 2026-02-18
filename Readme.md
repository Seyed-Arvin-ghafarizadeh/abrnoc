# 🚀 Professional RAG System (Chroma + MMR + DeepSeek)

A **production-style Retrieval-Augmented Generation (RAG)** system built with:

* 🔎 **Semantic Search** via Chroma
* 🧠 Embeddings via Sentence Transformers (`all-MiniLM-L6-v2`)
* 🤖 LLM Responses via DeepSeek (`deepseek-chat`)
* 📊 Smart **MMR reranking** for higher-quality context selection
* 🛡 Hallucination-controlled prompting

This system is designed to behave like a **strict, professional retrieval assistant** — answering **only from indexed documents**.

---

## 🧠 Architecture Overview

![Image](https://humanloop.com/blog/rag-architectures/branched-rag.png)

![Image](https://qdrant.tech/articles_data/what-is-a-vector-database/architecture-vector-db.png)

![Image](https://www.researchgate.net/publication/382065588/figure/fig1/AS%3A11431281259217290%401720408421088/An-analysis-of-the-Maximal-Marginal-Relevance-a-The-candidate-vectors-are-located-on.jpg)

![Image](https://miro.medium.com/1%2AWtyp0ZfPCfZ3AvaORAHXrg.png)

### Pipeline Flow

1. 📄 Load `data.txt`
2. ✂️ Chunk text with overlap
3. 🔢 Generate embeddings
4. 🗄 Store in Chroma (persistent)
5. 🔍 Retrieve Top-K matches
6. 🧮 Apply **MMR reranking**
7. 🧠 Send refined context to LLM
8. 🤖 Return grounded answer

---

# ✨ Features

## 🔹 1. Smart Chunking

* Chunk size: `400`
* Overlap: `60`
* Minimum chunk length filter
* Max chunk protection: `15000`

Prevents:

* Infinite loops
* Tiny useless chunks
* Memory explosions

---

## 🔹 2. Adaptive Retrieval

Instead of blindly using Top-K results:

* Retrieves `TOP_K = 8`
* Applies similarity threshold
* Falls back safely if too strict

This reduces irrelevant context.

---

## 🔹 3. MMR (Maximal Marginal Relevance)

Uses diversity-aware reranking:

```
score = λ * relevance − (1 − λ) * redundancy
```

Benefits:

* Reduces duplicate chunks
* Improves answer coverage
* Produces cleaner context

Final context size:

```
FINAL_CONTEXT_K = 5
```

---

## 🔹 4. Hallucination Control

The system prompt enforces:

* ✅ Answer ONLY from context
* ❌ No outside knowledge
* ❌ No guessing
* 🛑 If missing info →

  > "I don't have enough information to answer this."

Temperature is set to `0.2` for stability.

---

## 🔹 5. Smart Reindexing

* Stores file modification time
* Skips re-indexing if no changes
* Automatically rebuilds collection if file updated

---

# 📦 Installation

```bash
pip install chromadb
pip install sentence-transformers
pip install openai
pip install numpy
```

---

# 🔑 Environment Setup

Set your DeepSeek API key:

```bash
export DEEPSEEK_API_KEY="your_api_key_here"
```

Or modify inside the script:

```python
LLM_API_KEY = "your_key"
```

---

# 📂 Project Structure

```
project/
│
├── data.txt              # Your knowledge base
├── file_metadata.txt     # Auto-generated timestamp file
├── chroma_db/            # Persistent vector database
├── rag_system.py         # Main script
└── README.md
```

---

# ▶️ How To Run

```bash
python rag_system.py
```

Then:

```
Ask: What is the refund policy?
```

Type:

```
exit
```

to quit.

---

# 🧮 Core Components Explained

## 1️⃣ SemanticEmbeddingFunction

Wraps SentenceTransformer to work with Chroma.

Model used:

```
all-MiniLM-L6-v2
```

Embeddings are:

* Normalized
* Cosine similarity ready

---

## 2️⃣ Chunking Strategy

```python
CHUNK_SIZE = 400
OVERLAP = 60
```

Why overlap?

Because:

* Prevents context fragmentation
* Maintains semantic continuity
* Improves recall

---

## 3️⃣ Retrieval Strategy

| Step               | Purpose             |
| ------------------ | ------------------- |
| Top-K = 8          | Wide recall         |
| Adaptive Threshold | Remove weak matches |
| MMR → 5            | Final clean context |

This mimics enterprise-grade RAG.

---

## 4️⃣ Controlled Prompting

System prompt:

```
You are a strict retrieval-based assistant.
```

This ensures:

* Deterministic answers
* No hallucinations
* No creative filling

---

# 🛡 Production-Ready Safeguards

✔ Persistent database
✔ Safe chunk loop logic
✔ Adaptive filtering
✔ MMR reranking
✔ Low temperature
✔ Context-only answering
✔ Auto re-index detection

---

# ⚙ Configuration

You can tune:

```python
CHUNK_SIZE = 400
OVERLAP = 60
TOP_K = 8
FINAL_CONTEXT_K = 5
MAX_CHUNKS = 15000
```

### If you want:

* Higher recall → increase `TOP_K`
* More diversity → lower `lambda_param`
* More precise answers → lower `FINAL_CONTEXT_K`

---

# 🧪 When To Use This

Ideal for:

* 📚 Internal documentation bots
* 🏢 Enterprise knowledge bases
* 📄 Policy retrieval systems
* 🔐 Legal / compliance Q&A
* 📘 Large text corpus querying

---

# 🚧 Limitations

* Works on single `data.txt` file (can be extended)
* No multi-file metadata tagging (yet)
* No streaming responses
* Embedding model runs locally (CPU heavy)

---

# 🔥 Future Improvements

* Multi-file ingestion
* Metadata filtering
* Hybrid search (keyword + semantic)
* Streaming token output
* Cross-encoder reranking
* Evaluation metrics (RAGAS)

---

# 🏁 Summary

This is a **professional, safe, optimized RAG system** featuring:

* Persistent vector storage
* Smart chunking
* Adaptive similarity filtering
* MMR reranking
* Strict hallucination control
* Production-like architecture



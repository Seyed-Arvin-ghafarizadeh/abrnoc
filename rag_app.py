import os
from uuid import uuid4
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import numpy as np

# ==========================================
# SETTINGS
# ==========================================
DB_DIR = "./chroma_db"
COLLECTION_NAME = "pro_rag_collection"
DATA_FILE = "data.txt"
METADATA_FILE = "file_metadata.txt"

CHUNK_SIZE = 400
OVERLAP = 60
TOP_K = 8                 # retrieve more initially
FINAL_CONTEXT_K = 5       # rerank down to best 5
MAX_CHUNKS = 15000

# ==========================================
# LLM CONFIG
# ==========================================
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "-------------Enter your token -----------------")
LLM_BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-chat"

# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================
print("🔄 Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================================
# INIT LLM
# ==========================================
try:
    llm_client = OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL
    )
    print(f"✅ LLM initialized ({LLM_MODEL})")
except Exception as e:
    print(f"⚠️ LLM init failed: {e}")
    llm_client = None

# ==========================================
# EMBEDDING WRAPPER
# ==========================================
class SemanticEmbeddingFunction(embedding_functions.EmbeddingFunction):
    def __init__(self, model):
        self.model = model
        super().__init__()

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

embedding_function = SemanticEmbeddingFunction(embedding_model)

# ==========================================
# INIT CHROMA
# ==========================================
if not os.path.exists(DB_DIR):
    os.makedirs(DB_DIR)

chroma_client = chromadb.Client(
    Settings(persist_directory=DB_DIR, is_persistent=True)
)

try:
    collection = chroma_client.get_collection(COLLECTION_NAME)
    print("⚠️ Using existing collection")
except:
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )
    print("✅ New collection created")

# ==========================================
# SAFE CHUNKING
# ==========================================
def chunk_text(text):
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + CHUNK_SIZE, text_len)
        chunk = text[start:end].strip()

        if len(chunk) > 50:
            chunks.append(chunk)

        if len(chunks) >= MAX_CHUNKS:
            print("⚠️ Max chunk limit reached.")
            break

        new_start = end - OVERLAP
        if new_start <= start:
            new_start = start + CHUNK_SIZE
        start = new_start

    return chunks

# ==========================================
# INDEX DOCUMENTS
# ==========================================
def index_documents(file_path):
    global collection

    if not os.path.exists(file_path):
        raise FileNotFoundError("❌ data.txt not found")

    file_modified_time = os.path.getmtime(file_path)

    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, "r") as f:
            saved_time = float(f.read())
        if saved_time == file_modified_time and collection.count() > 0:
            print("⚠️ No changes. Skipping indexing.")
            return
        else:
            print("🔄 Rebuilding collection...")
            chroma_client.delete_collection(COLLECTION_NAME)
            collection = chroma_client.create_collection(
                name=COLLECTION_NAME,
                embedding_function=embedding_function
            )

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    print(f"📄 Chunks created: {len(chunks)}")

    ids = [str(uuid4()) for _ in chunks]

    for i in range(0, len(chunks), 100):
        collection.add(
            documents=chunks[i:i+100],
            ids=ids[i:i+100]
        )

    with open(METADATA_FILE, "w") as f:
        f.write(str(file_modified_time))

    print(f"✅ Indexed {collection.count()} chunks")

# ==========================================
# MMR RERANKING (Better Ranking)
# ==========================================
def mmr_rerank(query_embedding, docs, doc_embeddings, top_k=FINAL_CONTEXT_K, lambda_param=0.7):
    selected = []
    selected_indices = []

    similarities = np.dot(doc_embeddings, query_embedding)

    while len(selected) < min(top_k, len(docs)):
        if len(selected) == 0:
            idx = np.argmax(similarities)
        else:
            mmr_scores = []
            for i in range(len(docs)):
                if i in selected_indices:
                    mmr_scores.append(-np.inf)
                    continue
                diversity = max(np.dot(doc_embeddings[i], doc_embeddings[j]) for j in selected_indices)
                score = lambda_param * similarities[i] - (1 - lambda_param) * diversity
                mmr_scores.append(score)
            idx = np.argmax(mmr_scores)

        selected.append(docs[idx])
        selected_indices.append(idx)

    return selected

# ==========================================
# PROFESSIONAL RAG QUERY
# ==========================================
def query_rag(user_query):
    if collection.count() == 0:
        return "❌ No documents indexed."

    # Retrieve more than needed
    results = collection.query(
        query_texts=[user_query],
        n_results=TOP_K,
        include=["documents", "embeddings"]
    )

    docs = results["documents"][0]
    doc_embeddings = np.array(results["embeddings"][0])

    if not docs:
        return "❌ No relevant documents found."

    query_embedding = embedding_model.encode([user_query], normalize_embeddings=True)[0]

    # Adaptive threshold
    similarities = np.dot(doc_embeddings, query_embedding)
    mean_sim = np.mean(similarities)

    adaptive_threshold = mean_sim * 0.85

    filtered_docs = [
        doc for doc, sim in zip(docs, similarities)
        if sim >= adaptive_threshold
    ]

    if len(filtered_docs) < 2:
        filtered_docs = docs  # fallback

    # MMR reranking
    filtered_embeddings = np.array([
        embedding_model.encode(doc, normalize_embeddings=True)
        for doc in filtered_docs
    ])

    final_docs = mmr_rerank(
        query_embedding,
        filtered_docs,
        filtered_embeddings
    )

    context = "\n\n---\n\n".join(final_docs)

    if llm_client is None:
        return context

    # Hallucination-controlled prompt
    system_prompt = """
You are a strict retrieval-based assistant.

RULES:
1. Answer ONLY using the provided context.
2. If the answer is not clearly present, say:
   "I don't have enough information to answer this."
3. Do NOT use outside knowledge.
4. Cite exact phrases when possible.
"""

    user_prompt = f"""
Context:
{context}

Question:
{user_query}

Answer:
"""

    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        max_tokens=500
    )

    return response.choices[0].message.content

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    print("🚀 Professional RAG System Starting...\n")
    index_documents(DATA_FILE)

    print("\n💬 Ask questions (type 'exit' to quit)\n")

    while True:
        query = input("Ask: ").strip()
        if query.lower() in ["exit", "quit"]:
            break
        if not query:
            continue

        answer = query_rag(query)
        print("\n🤖 Answer:\n")
        print(answer)
        print("\n" + "-" * 60)


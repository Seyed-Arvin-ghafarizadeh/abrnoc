import streamlit as st
import time
from rag_app import index_documents, query_rag

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# CUSTOM STYLING (ChatGPT-like UI)
# ==========================================
st.markdown("""
<style>
body {
    background-color: #0E1117;
}

.chat-message {
    padding: 1.2rem;
    border-radius: 12px;
    margin-bottom: 10px;
    display: flex;
    flex-direction: column;
}

.user-message {
    background-color: #1E293B;
    align-self: flex-end;
}

.bot-message {
    background-color: #111827;
    border: 1px solid #2D3748;
}

.chat-container {
    max-width: 900px;
    margin: auto;
}

.stTextInput>div>div>input {
    background-color: #1F2937;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.title("⚙️ Settings")

    if st.button("🔄 Reindex data.txt"):
        with st.spinner("Reindexing..."):
            try:
                index_documents("data.txt")
                st.success("Indexed successfully!")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### ℹ️ System Info")
    st.markdown("""
    - Embeddings: MiniLM
    - Vector DB: ChromaDB
    - LLM: DeepSeek
    """)

# ==========================================
# MAIN TITLE
# ==========================================
st.title("🤖 RAG Assistant")
st.caption("Retrieval-Augmented Generation with adaptive ranking")

# ==========================================
# SESSION STATE (Chat Memory)
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================
chat_container = st.container()

with chat_container:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(
                f"""
                <div class="chat-container">
                    <div class="chat-message user-message">
                        <b>You</b><br>{message["content"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="chat-container">
                    <div class="chat-message bot-message">
                        <b>Assistant</b><br>{message["content"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

# ==========================================
# CHAT INPUT (Like ChatGPT)
# ==========================================
prompt = st.chat_input("Ask something about your documents...")

if prompt:

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = query_rag(prompt)

            # Simulate streaming effect
            placeholder = st.empty()
            full_response = ""
            for chunk in response.split():
                full_response += chunk + " "
                time.sleep(0.02)
                placeholder.markdown(full_response)

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

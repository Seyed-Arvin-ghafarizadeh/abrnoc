# run_app.py
from streamlit_desktop_app import start_desktop_app

# This launches your existing Streamlit frontend in a native window
start_desktop_app(
    script_path="frontend.py", 
    title="RAG Assistant",
    width=1200,
    height=800
)
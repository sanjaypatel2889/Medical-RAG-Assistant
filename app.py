"""
RAGnosis-AI: Medical RAG Chatbot
================================
Main Streamlit application entry point.

A production-grade RAG system for medical document Q&A.
This UI is thin and API-driven - all logic runs through the Flask backend.

Run with: streamlit run app.py

Requirements:
- Flask API must be running (python run_api.py)
- Vector index should be built for queries to work
"""

import streamlit as st
import requests
import time
from pathlib import Path
from typing import Optional
import tempfile
import os

# =============================================================================
# Configuration
# =============================================================================
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5000")
API_TIMEOUT = 60  # seconds

# Page configuration
st.set_page_config(
    page_title="RAGnosis-AI | Medical RAG Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# API Client Functions
# =============================================================================
def check_api_health() -> dict:
    """Check API health status."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/api/health",
            timeout=10,
        )
        if response.status_code == 200:
            try:
                result = response.json()
                # Ensure result is a dict
                if isinstance(result, dict):
                    return result
                return {"status": "error", "message": "Invalid response format from API"}
            except ValueError:
                return {"status": "error", "message": "Invalid JSON from API"}
        return {"status": "error", "message": f"Status code: {response.status_code}"}
    except requests.exceptions.ConnectionError:
        return {"status": "offline", "message": "API server is not running"}
    except requests.exceptions.Timeout:
        return {"status": "timeout", "message": "API request timed out"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_api_status() -> dict:
    """Get detailed API status."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/api/status",
            timeout=10,
        )
        if response.status_code == 200:
            try:
                result = response.json()
                if isinstance(result, dict):
                    return result
            except ValueError:
                pass
        return None
    except Exception:
        return None


def ingest_document(file_path: str, options: dict = None) -> dict:
    """Ingest a document via API."""
    try:
        payload = {"path": file_path}
        if options:
            payload["options"] = options

        response = requests.post(
            f"{API_BASE_URL}/api/ingest",
            json=payload,
            timeout=API_TIMEOUT,
        )

        # Safely parse JSON response
        try:
            result = response.json()
        except ValueError:
            # JSON decode error - return error dict
            return {"success": False, "error": {"message": f"Invalid JSON response from server (status {response.status_code})"}}

        # Ensure result is a dict (API might return a string in edge cases)
        if not isinstance(result, dict):
            return {"success": False, "error": {"message": f"Unexpected response format from server: {type(result).__name__}"}}

        return result
    except requests.exceptions.Timeout:
        return {"success": False, "error": {"message": "Ingestion timed out"}}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": {"message": "Cannot connect to API server. Is it running?"}}
    except Exception as e:
        return {"success": False, "error": {"message": str(e)}}


def query_rag(query: str, options: dict = None) -> dict:
    """Query the RAG system via API."""
    try:
        payload = {"query": query}
        if options:
            payload["options"] = options

        response = requests.post(
            f"{API_BASE_URL}/api/query",
            json=payload,
            timeout=API_TIMEOUT,
        )

        # Safely parse JSON response
        try:
            result = response.json()
        except ValueError:
            return {"success": False, "error": {"message": f"Invalid JSON response from server (status {response.status_code})"}}

        # Ensure result is a dict
        if not isinstance(result, dict):
            return {"success": False, "error": {"message": f"Unexpected response format from server: {type(result).__name__}"}}

        return result
    except requests.exceptions.Timeout:
        return {"success": False, "error": {"message": "Query timed out"}}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": {"message": "Cannot connect to API server. Is it running?"}}
    except Exception as e:
        return {"success": False, "error": {"message": str(e)}}


# =============================================================================
# Session State Initialization
# =============================================================================
def init_session_state():
    """Initialize Streamlit session state."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "api_status" not in st.session_state:
        st.session_state.api_status = None

    if "index_loaded" not in st.session_state:
        st.session_state.index_loaded = False

    if "last_health_check" not in st.session_state:
        st.session_state.last_health_check = 0


def refresh_api_status():
    """Refresh API status if needed."""
    current_time = time.time()
    # Refresh every 30 seconds
    if current_time - st.session_state.last_health_check > 30:
        health = check_api_health()
        st.session_state.api_status = health

        if health.get("status") in ["healthy", "degraded"]:
            status = get_api_status()
            if status:
                st.session_state.index_loaded = status.get("index", {}).get("loaded", False)

        st.session_state.last_health_check = current_time


# =============================================================================
# UI Components
# =============================================================================
def render_header():
    """Render the application header."""
    st.title("🏥 RAGnosis-AI")
    st.markdown("**Medical Document Q&A powered by Retrieval-Augmented Generation**")
    st.markdown("---")


def render_sidebar():
    """Render the sidebar with configuration and upload."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Status
        st.subheader("API Status")
        health = st.session_state.api_status

        if health is None:
            st.info("Checking API status...")
            health = check_api_health()
            st.session_state.api_status = health
            st.rerun()

        status = health.get("status", "unknown")
        if status == "healthy":
            st.success("✅ API Online")
        elif status == "degraded":
            st.warning("⚠️ API Degraded (Index not loaded)")
        elif status == "offline":
            st.error("❌ API Offline")
            st.caption("Start the API with: `python run_api.py`")
        else:
            st.error(f"❌ API Error: {health.get('message', 'Unknown')}")

        # Refresh button
        if st.button("🔄 Refresh Status"):
            st.session_state.last_health_check = 0
            st.rerun()

        st.markdown("---")

        # Index Status
        st.subheader("Index Status")
        if st.session_state.index_loaded:
            api_status = get_api_status()
            if api_status:
                index_info = api_status.get("index", {})
                st.success(f"✅ Index Loaded")
                st.metric("Documents Indexed", index_info.get("num_vectors", 0))
            else:
                st.success("✅ Index Loaded")
        else:
            st.warning("⚠️ No index loaded")
            st.caption("Upload documents to build the index")

        st.markdown("---")

        # RAG Configuration
        st.subheader("RAG Settings")

        top_k = st.slider(
            "Top K Results",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of document chunks to retrieve",
        )

        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Minimum similarity score for retrieval",
        )

        include_sources = st.checkbox(
            "Show Sources",
            value=True,
            help="Display source citations with answers",
        )

        # Store settings in session state
        st.session_state.rag_settings = {
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "include_sources": include_sources,
            "include_disclaimer": True,
        }

        st.markdown("---")

        # Document Upload Section
        render_document_upload()

        st.markdown("---")

        # Clear Chat
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()


def render_document_upload():
    """Render document upload section."""
    st.subheader("📄 Document Upload")

    uploaded_file = st.file_uploader(
        "Upload Medical Documents",
        type=["pdf", "txt"],
        help="Upload PDF or TXT files to build the knowledge base",
    )

    if uploaded_file is not None:
        # Check API status first
        if st.session_state.api_status.get("status") == "offline":
            st.error("Cannot upload - API is offline")
            return

        # Show file info
        st.caption(f"File: {uploaded_file.name}")
        st.caption(f"Size: {uploaded_file.size / 1024:.1f} KB")

        # Ingestion options
        with st.expander("Ingestion Options"):
            chunk_size = st.number_input(
                "Chunk Size",
                min_value=100,
                max_value=2000,
                value=500,
            )
            chunk_overlap = st.number_input(
                "Chunk Overlap",
                min_value=0,
                max_value=200,
                value=50,
            )
            rebuild_index = st.checkbox(
                "Rebuild Index",
                value=False,
                help="Clear existing index before ingestion",
            )

        if st.button("📥 Ingest Document", type="primary"):
            with st.spinner("Processing document..."):
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix,
                ) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name

                try:
                    # Call API
                    result = ingest_document(
                        tmp_path,
                        options={
                            "chunk_size": chunk_size,
                            "chunk_overlap": chunk_overlap,
                            "rebuild_index": rebuild_index,
                        },
                    )

                    # Handle result safely
                    if not isinstance(result, dict):
                        st.error(f"❌ Ingestion failed: Invalid response from server")
                    elif result.get("success"):
                        data = result.get("data", {})
                        st.success(
                            f"✅ Ingestion complete!\n\n"
                            f"- Chunks created: {data.get('chunks_created', 0)}\n"
                            f"- Index size: {data.get('index_size', 0)}\n"
                            f"- Time: {data.get('processing_time_ms', 0):.0f}ms"
                        )
                        st.session_state.index_loaded = True
                        st.session_state.last_health_check = 0
                    else:
                        error = result.get("error", "Unknown error")
                        if isinstance(error, dict):
                            message = error.get("message", "Unknown error")
                        else:
                            message = str(error) if error else "Unknown error"
                        st.error(f"❌ Ingestion failed: {message}")

                except Exception as e:
                    st.error(f"❌ Ingestion failed: {str(e)}")

                finally:
                    # Cleanup temp file
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass


def render_chat_interface():
    """Render the main chat interface."""
    st.subheader("💬 Ask a Medical Question")

    # Check if ready to query
    api_online = st.session_state.api_status and st.session_state.api_status.get("status") in ["healthy", "degraded"]

    if not api_online:
        st.warning("⚠️ API is offline. Please start the API server first.")
        st.code("python run_api.py", language="bash")
        return

    if not st.session_state.index_loaded:
        st.info("📄 No documents indexed yet. Queries will use web search for medical information.")

    # Chat input - always enabled when API is online (web search fallback)
    query = st.chat_input(
        "Enter your medical question...",
        disabled=False,
    )

    if query:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": query,
        })

        # Query the API
        with st.spinner("Searching knowledge base..."):
            result = query_rag(
                query,
                options=st.session_state.get("rag_settings", {}),
            )

        # Process result
        if result.get("success"):
            data = result.get("data", {})
            response = {
                "role": "assistant",
                "content": data.get("answer", "No answer generated."),
                "sources": data.get("sources", []),
                "confidence": data.get("confidence", 0),
                "latency": data.get("latency", {}),
                "has_answer": data.get("has_answer", False),
                "disclaimer": data.get("disclaimer", ""),
                "is_web_sourced": data.get("is_web_sourced", False),
            }
        else:
            error = result.get("error", "Unknown error")
            if isinstance(error, dict):
                error_message = error.get("message", "Unknown error")
            else:
                error_message = str(error)
            response = {
                "role": "assistant",
                "content": f"Error: {error_message}",
                "sources": [],
                "confidence": 0,
                "latency": {},
                "has_answer": False,
                "disclaimer": "",
            }

        st.session_state.chat_history.append(response)
        st.rerun()

    # Display chat history
    render_chat_history()


def render_chat_history():
    """Render the chat history."""
    for message in st.session_state.chat_history:
        role = message.get("role", "user")

        if role == "user":
            with st.chat_message("user"):
                st.write(message.get("content", ""))
        else:
            with st.chat_message("assistant"):
                # Check if web-sourced
                is_web_sourced = message.get("is_web_sourced", False)

                # Web source indicator
                if is_web_sourced:
                    st.markdown("🌐 **Web Search Result**")
                    st.caption("Information retrieved from web sources")

                # Answer
                st.write(message.get("content", ""))

                # Metrics row
                col1, col2, col3 = st.columns(3)

                confidence = message.get("confidence", 0)
                latency = message.get("latency", {})

                with col1:
                    confidence_pct = confidence * 100
                    if is_web_sourced:
                        st.info(f"Confidence: {confidence_pct:.0f}% (Web)")
                    elif confidence >= 0.7:
                        st.success(f"Confidence: {confidence_pct:.0f}%")
                    elif confidence >= 0.4:
                        st.warning(f"Confidence: {confidence_pct:.0f}%")
                    else:
                        st.error(f"Confidence: {confidence_pct:.0f}%")

                with col2:
                    total_ms = latency.get("total_ms", 0)
                    st.info(f"Latency: {total_ms:.0f}ms")

                with col3:
                    retrieval_ms = latency.get("retrieval_ms", 0)
                    generation_ms = latency.get("generation_ms", 0)
                    st.caption(f"Retrieval: {retrieval_ms:.0f}ms | Generation: {generation_ms:.0f}ms")

                # Sources
                sources = message.get("sources", [])
                if sources and st.session_state.get("rag_settings", {}).get("include_sources", True):
                    source_label = "🌐 Web Sources" if is_web_sourced else "📚 Sources"
                    with st.expander(f"{source_label} ({len(sources)})"):
                        for source in sources:
                            doc = source.get("document", "Unknown")
                            page = source.get("page")
                            score = source.get("relevance_score", 0)
                            url = source.get("url", "")
                            is_web = source.get("is_web_source", False)

                            if is_web and url:
                                st.markdown(f"- **{doc}**\n  [{url}]({url})")
                            elif page:
                                st.markdown(f"- **{doc}**, Page {page} (Score: {score:.2f})")
                            else:
                                st.markdown(f"- **{doc}** (Score: {score:.2f})")

                # Disclaimer
                disclaimer = message.get("disclaimer", "")
                if disclaimer:
                    if is_web_sourced:
                        st.warning(f"⚠️ {disclaimer}")
                    else:
                        st.caption(f"⚠️ {disclaimer}")


def render_medical_disclaimer():
    """Render the medical disclaimer footer."""
    st.markdown("---")
    st.markdown(
        """
        <div style="background-color: #fff3cd; padding: 15px; border-radius: 5px; border-left: 4px solid #ffc107;">
        <strong>⚠️ Medical Disclaimer</strong><br>
        This tool is for informational purposes only and does not constitute medical advice.
        Always consult a qualified healthcare professional for medical decisions.
        The information provided may not be accurate, complete, or up-to-date.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    """Render the application footer."""
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.caption("RAGnosis-AI v1.0.0")

    with col2:
        st.caption("Powered by Flan-T5 & FAISS")

    with col3:
        st.caption("Built with Streamlit")


# =============================================================================
# Main Application
# =============================================================================
def main():
    """Main application entry point."""
    # Initialize session state
    init_session_state()

    # Refresh API status
    refresh_api_status()

    # Render UI
    render_header()
    render_sidebar()

    # Main content area
    render_chat_interface()

    # Footer
    render_medical_disclaimer()
    render_footer()


if __name__ == "__main__":
    main()

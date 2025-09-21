import streamlit as st
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.database.chroma_store import ChromaVectorStore
from src.rag.document_loader import DocumentLoader
from src.rag.retrieval import RAGRetriever
from src.agents.coordinator import MultiAgentCoordinator
from src.utils.config import settings

@st.cache_resource
def initialize_assistant():
    """Initialize the research assistant components"""
    vector_store = ChromaVectorStore()
    document_loader = DocumentLoader(vector_store)
    rag_retriever = RAGRetriever(vector_store)
    coordinator = MultiAgentCoordinator(rag_retriever)

    return {
        'vector_store': vector_store,
        'document_loader': document_loader,
        'rag_retriever': rag_retriever,
        'coordinator': coordinator
    }

def main():
    st.set_page_config(
        page_title="Multi-Agent Research Assistant",
        page_icon="🔍",
        layout="wide"
    )

    st.title("🔍 Multi-Agent Research Assistant")
    st.markdown("---")

    # Check API key
    if not settings.openai_api_key:
        st.error("OpenAI API key is not set. Please set the OPENAI_API_KEY environment variable.")
        st.stop()

    # Initialize components
    try:
        components = initialize_assistant()
    except Exception as e:
        st.error(f"Error initializing assistant: {str(e)}")
        st.stop()

    # Sidebar for document management
    with st.sidebar:
        st.header("📚 Knowledge Base")

        # Display current document count
        doc_count = components['vector_store'].get_collection_count()
        st.metric("Documents in KB", doc_count)

        st.subheader("Add Documents")

        # File upload
        uploaded_files = st.file_uploader(
            "Upload files",
            accept_multiple_files=True,
            type=['txt', 'pdf', 'docx', 'md']
        )

        # URL input
        urls = st.text_area(
            "Or enter URLs (one per line)",
            placeholder="https://example.com/document1\nhttps://example.com/document2"
        )

        if st.button("Ingest Documents"):
            sources = []

            # Handle uploaded files
            if uploaded_files:
                for file in uploaded_files:
                    # Save uploaded file temporarily
                    temp_path = f"./temp_{file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(file.read())
                    sources.append(temp_path)

            # Handle URLs
            if urls.strip():
                url_list = [url.strip() for url in urls.strip().split('\n') if url.strip()]
                sources.extend(url_list)

            if sources:
                with st.spinner("Ingesting documents..."):
                    try:
                        doc_ids = components['document_loader'].ingest_documents(sources)
                        st.success(f"Successfully ingested {len(doc_ids)} document chunks!")

                        # Clean up temp files
                        for source in sources:
                            if source.startswith('./temp_') and os.path.exists(source):
                                os.remove(source)

                        st.rerun()
                    except Exception as e:
                        st.error(f"Error ingesting documents: {str(e)}")
            else:
                st.warning("Please upload files or enter URLs first.")

    # Main area for research
    st.header("🎯 Research Query")

    query = st.text_input(
        "Enter your research question:",
        placeholder="What are the latest developments in artificial intelligence?"
    )

    if st.button("🔍 Start Research", type="primary"):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            with st.spinner("Conducting research..."):
                try:
                    result = components['coordinator'].process_query(query)

                    # Display results
                    st.success("Research completed!")

                    # Show research tasks
                    st.subheader("📋 Research Tasks Executed")
                    for i, task in enumerate(result['research_tasks'], 1):
                        st.write(f"{i}. {task}")

                    # Show final report
                    st.subheader("📊 Research Report")
                    st.markdown(result['final_report'])

                    # Show individual research results in expander
                    with st.expander("🔍 Detailed Research Results"):
                        for i, research_result in enumerate(result['research_results'], 1):
                            st.write(f"**Task {i}: {research_result['query']}**")
                            st.write(f"**Analysis:** {research_result['analysis']}")
                            st.write(f"**Summary:** {research_result['summary']}")
                            st.write("---")

                except Exception as e:
                    st.error(f"Error during research: {str(e)}")

    # Simple query interface
    st.header("💬 Quick Query")
    st.write("Ask a simple question directly to the knowledge base:")

    simple_query = st.text_input(
        "Enter a simple question:",
        placeholder="What is machine learning?"
    )

    if st.button("Ask Question"):
        if not simple_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching knowledge base..."):
                try:
                    result = components['rag_retriever'].query(simple_query)

                    st.subheader("Answer")
                    st.write(result['answer'])

                    if result['sources']:
                        with st.expander("📚 Sources"):
                            for i, source in enumerate(result['sources'], 1):
                                st.write(f"**Source {i}:**")
                                st.write(f"Content: {source['content']}")
                                st.write(f"Relevance Score: {source['score']:.3f}")
                                if source['metadata']:
                                    st.write(f"Metadata: {source['metadata']}")
                                st.write("---")

                except Exception as e:
                    st.error(f"Error querying knowledge base: {str(e)}")

if __name__ == "__main__":
    main()
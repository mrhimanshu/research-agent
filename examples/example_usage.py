#!/usr/bin/env python3
"""
Example usage of the Multi-Agent Research Assistant
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.database.chroma_store import ChromaVectorStore
from src.rag.document_loader import DocumentLoader
from src.rag.retrieval import RAGRetriever
from src.agents.coordinator import MultiAgentCoordinator

def example_basic_usage():
    """Example of basic research assistant usage"""
    print("=== Basic Usage Example ===")

    # Initialize components
    vector_store = ChromaVectorStore(collection_name="example_collection")
    document_loader = DocumentLoader(vector_store)
    rag_retriever = RAGRetriever(vector_store)
    coordinator = MultiAgentCoordinator(rag_retriever)

    # Example documents (you can replace these with actual file paths or URLs)
    sample_documents = [
        """
        Artificial Intelligence (AI) is rapidly transforming various industries.
        Machine learning, a subset of AI, enables computers to learn and improve
        from experience without being explicitly programmed. Deep learning,
        which uses neural networks with multiple layers, has shown remarkable
        success in image recognition, natural language processing, and game playing.
        """,

        """
        The field of natural language processing (NLP) has seen significant
        advancements with the introduction of transformer models. These models,
        such as GPT and BERT, have revolutionized how machines understand and
        generate human language. They are now used in applications ranging
        from chatbots to automated content generation.
        """,

        """
        Computer vision is another important area of AI that focuses on enabling
        machines to interpret and understand visual information. Recent developments
        in convolutional neural networks (CNNs) have made it possible for computers
        to achieve human-level performance in tasks such as object detection,
        image classification, and facial recognition.
        """
    ]

    # Ingest sample documents
    print("Ingesting sample documents...")
    doc_ids = vector_store.add_documents(sample_documents, [
        {"source": "AI_overview", "topic": "artificial_intelligence"},
        {"source": "NLP_advances", "topic": "natural_language_processing"},
        {"source": "Computer_vision", "topic": "computer_vision"}
    ])
    print(f"Ingested {len(doc_ids)} document chunks")

    # Perform research
    research_query = "What are the key advancements in artificial intelligence and machine learning?"

    print(f"\nConducting research on: {research_query}")
    result = coordinator.process_query(research_query)

    # Display results
    print("\n" + "="*60)
    print("RESEARCH RESULTS")
    print("="*60)
    print(f"Query: {result['user_query']}")
    print(f"\nResearch Tasks:")
    for i, task in enumerate(result['research_tasks'], 1):
        print(f"  {i}. {task}")

    print(f"\nFinal Report:")
    print("-" * 40)
    print(result['final_report'])

    # Clean up
    vector_store.delete_collection()
    print("\n✓ Example completed and cleaned up")

def example_document_ingestion():
    """Example of document ingestion from various sources"""
    print("\n=== Document Ingestion Example ===")

    vector_store = ChromaVectorStore(collection_name="ingestion_example")
    document_loader = DocumentLoader(vector_store)

    # Example sources (replace with actual file paths or URLs)
    sources = [
        # "path/to/your/document.pdf",
        # "path/to/your/document.docx",
        # "https://example.com/article",
    ]

    # For this example, we'll create a sample text file
    sample_file = "sample_document.txt"
    with open(sample_file, 'w') as f:
        f.write("""
        This is a sample document about renewable energy.
        Solar power and wind energy are becoming increasingly cost-effective.
        Many countries are investing heavily in renewable energy infrastructure
        to reduce carbon emissions and combat climate change.
        """)

    sources.append(sample_file)

    print("Ingesting documents from various sources...")
    try:
        doc_ids = document_loader.ingest_documents(sources)
        print(f"Successfully ingested {len(doc_ids)} document chunks")
        print(f"Total documents in collection: {vector_store.get_collection_count()}")
    except Exception as e:
        print(f"Error during ingestion: {e}")

    # Clean up
    if os.path.exists(sample_file):
        os.remove(sample_file)
    vector_store.delete_collection()
    print("✓ Example completed and cleaned up")

def example_simple_query():
    """Example of simple RAG query"""
    print("\n=== Simple Query Example ===")

    vector_store = ChromaVectorStore(collection_name="query_example")
    rag_retriever = RAGRetriever(vector_store)

    # Add some sample content
    sample_content = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "Machine learning algorithms can be implemented efficiently using Python libraries like scikit-learn.",
        "Data science projects often use Python with libraries such as pandas, numpy, and matplotlib."
    ]

    vector_store.add_documents(sample_content)

    # Perform simple query
    query = "What is Python used for?"
    print(f"Query: {query}")

    result = rag_retriever.query(query)

    print("\nAnswer:")
    print(result['answer'])

    print("\nSources:")
    for i, source in enumerate(result['sources'], 1):
        print(f"{i}. {source['content']} (Score: {source['score']:.3f})")

    # Clean up
    vector_store.delete_collection()
    print("\n✓ Example completed and cleaned up")

if __name__ == "__main__":
    print("Multi-Agent Research Assistant - Examples")
    print("=" * 50)

    try:
        example_basic_usage()
        example_document_ingestion()
        example_simple_query()

        print("\n" + "="*50)
        print("All examples completed successfully!")
        print("="*50)

    except Exception as e:
        print(f"Error running examples: {e}")
        print("Make sure you have set your OPENAI_API_KEY environment variable.")
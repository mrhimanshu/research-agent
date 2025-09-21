#!/usr/bin/env python3

import os
import sys
import asyncio
from pathlib import Path
from typing import List, Optional

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.database.chroma_store import ChromaVectorStore
from src.rag.document_loader import DocumentLoader
from src.rag.retrieval import RAGRetriever
from src.agents.coordinator import MultiAgentCoordinator
from src.utils.config import settings

class ResearchAssistant:
    def __init__(self):
        self.vector_store = ChromaVectorStore()
        self.document_loader = DocumentLoader(self.vector_store)
        self.rag_retriever = RAGRetriever(self.vector_store)
        self.coordinator = MultiAgentCoordinator(self.rag_retriever)

    def ingest_documents(self, sources: List[str]) -> None:
        """Ingest documents into the knowledge base"""
        print(f"Ingesting {len(sources)} document(s)...")
        doc_ids = self.document_loader.ingest_documents(sources)
        print(f"Successfully ingested {len(doc_ids)} document chunks.")
        print(f"Total documents in knowledge base: {self.vector_store.get_collection_count()}")

    def research(self, query: str) -> dict:
        """Perform multi-agent research on a query"""
        print(f"\nStarting research on: {query}")
        print("-" * 50)

        result = self.coordinator.process_query(query)
        return result

    def print_research_results(self, result: dict) -> None:
        """Print formatted research results"""
        print(f"\n{'='*60}")
        print(f"RESEARCH REPORT")
        print(f"{'='*60}")
        print(f"Query: {result['user_query']}")
        print(f"\nResearch Tasks Executed:")
        for i, task in enumerate(result['research_tasks'], 1):
            print(f"  {i}. {task}")

        print(f"\n{'='*60}")
        print(f"FINAL REPORT")
        print(f"{'='*60}")
        print(result['final_report'])

def main():
    print("Multi-Agent Research Assistant")
    print("=" * 50)

    # Initialize the research assistant
    assistant = ResearchAssistant()

    while True:
        print("\nOptions:")
        print("1. Ingest documents")
        print("2. Ask research question")
        print("3. Exit")

        choice = input("\nEnter your choice (1-3): ").strip()

        if choice == "1":
            print("\nEnter document sources (file paths or URLs), one per line.")
            print("Press Enter twice to finish:")

            sources = []
            while True:
                source = input().strip()
                if not source:
                    break
                sources.append(source)

            if sources:
                try:
                    assistant.ingest_documents(sources)
                except Exception as e:
                    print(f"Error ingesting documents: {str(e)}")
            else:
                print("No sources provided.")

        elif choice == "2":
            query = input("\nEnter your research question: ").strip()
            if query:
                try:
                    result = assistant.research(query)
                    assistant.print_research_results(result)
                except Exception as e:
                    print(f"Error during research: {str(e)}")
            else:
                print("No query provided.")

        elif choice == "3":
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    # Check if OpenAI API key is set
    if not settings.openai_api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.")
        print("Please set your OpenAI API key in the .env file or as an environment variable.")
        sys.exit(1)

    main()
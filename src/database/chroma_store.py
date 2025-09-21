import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Optional, Any
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.utils.config import settings
import uuid

class ChromaVectorStore:
    def __init__(self, collection_name: str = "research_docs"):
        self.client = chromadb.PersistentClient(
            path=settings.chroma_db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embeddings = OpenAIEmbeddings(openai_api_key=settings.openai_api_key)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )

    def add_documents(self, documents: List[str], metadatas: Optional[List[Dict]] = None) -> List[str]:
        chunks = []
        chunk_metadatas = []
        doc_ids = []

        for i, doc in enumerate(documents):
            doc_chunks = self.text_splitter.split_text(doc)
            chunks.extend(doc_chunks)

            base_metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
            for j, chunk in enumerate(doc_chunks):
                chunk_id = str(uuid.uuid4())
                doc_ids.append(chunk_id)
                chunk_metadata = {**base_metadata, "chunk_index": j, "total_chunks": len(doc_chunks)}
                chunk_metadatas.append(chunk_metadata)

        embeddings = self.embeddings.embed_documents(chunks)

        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
            ids=doc_ids
        )

        return doc_ids

    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        query_embedding = self.embeddings.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )

        search_results = []
        for i in range(len(results["documents"][0])):
            search_results.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]  # Convert distance to similarity score
            })

        return search_results

    def delete_collection(self):
        self.client.delete_collection(name=self.collection_name)

    def get_collection_count(self) -> int:
        return self.collection.count()
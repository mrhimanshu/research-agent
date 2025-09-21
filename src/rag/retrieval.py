from typing import List, Dict, Any
from langchain.chat_models import ChatOpenAI
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from src.database.chroma_store import ChromaVectorStore
from src.utils.config import settings

class RAGRetriever:
    def __init__(self, vector_store: ChromaVectorStore):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.1,
            openai_api_key=settings.openai_api_key
        )

    def retrieve_relevant_docs(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        return self.vector_store.similarity_search(query, k=k)

    def generate_answer(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        context = "\n\n".join([doc["content"] for doc in context_docs])

        system_message = SystemMessage(content="""You are a research assistant. Use the provided context to answer the user's question accurately and comprehensively.
        If the context doesn't contain enough information to fully answer the question, say so and provide what information you can based on the context.
        Always cite which sources or documents your information comes from when possible.""")

        human_message = HumanMessage(content=f"""Context:
{context}

Question: {query}

Please provide a comprehensive answer based on the context provided above.""")

        messages = [system_message, human_message]
        response = self.llm.invoke(messages)
        return response.content

    def query(self, question: str, k: int = 5) -> Dict[str, Any]:
        relevant_docs = self.retrieve_relevant_docs(question, k=k)

        if not relevant_docs:
            return {
                "answer": "No relevant documents found in the knowledge base.",
                "sources": [],
                "query": question
            }

        answer = self.generate_answer(question, relevant_docs)

        sources = []
        for doc in relevant_docs:
            source_info = {
                "content": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                "metadata": doc["metadata"],
                "score": doc["score"]
            }
            sources.append(source_info)

        return {
            "answer": answer,
            "sources": sources,
            "query": question
        }
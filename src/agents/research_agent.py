from typing import Dict, Any, List, TypedDict
from langchain.chat_models import ChatOpenAI
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langchain.tools import BaseTool, tool
from src.rag.retrieval import RAGRetriever
from src.utils.config import settings
import json

class ResearchState(TypedDict):
    query: str
    documents: List[Dict[str, Any]]
    analysis: str
    summary: str
    next_action: str

class ResearchAgent:
    def __init__(self, rag_retriever: RAGRetriever):
        self.rag_retriever = rag_retriever
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.1,
            openai_api_key=settings.openai_api_key
        )

    @tool
    def search_knowledge_base(self, query: str) -> Dict[str, Any]:
        """Search the knowledge base for relevant information"""
        return self.rag_retriever.query(query, k=10)

    def analyze_query(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]

        system_message = SystemMessage(content="""You are a research analyst. Your job is to:
        1. Analyze the research query
        2. Determine what type of information is needed
        3. Identify key search terms and concepts
        4. Plan the research approach

        Provide your analysis in a structured format.""")

        human_message = HumanMessage(content=f"Research Query: {query}")

        messages = [system_message, human_message]
        response = self.llm.invoke(messages)

        return {
            "analysis": response.content,
            "next_action": "search"
        }

    def search_documents(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        result = self.search_knowledge_base.invoke({"query": query})

        return {
            "documents": result["sources"],
            "next_action": "synthesize"
        }

    def synthesize_findings(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        documents = state["documents"]
        analysis = state["analysis"]

        context = "\n\n".join([doc["content"] for doc in documents])

        system_message = SystemMessage(content="""You are a research synthesizer. Your job is to:
        1. Combine information from multiple sources
        2. Identify key themes and patterns
        3. Create a comprehensive summary
        4. Highlight any contradictions or gaps in the information
        5. Provide actionable insights

        Create a well-structured research summary.""")

        human_message = HumanMessage(content=f"""
        Research Query: {query}

        Initial Analysis: {analysis}

        Retrieved Documents:
        {context}

        Please provide a comprehensive synthesis of the findings.""")

        messages = [system_message, human_message]
        response = self.llm.invoke(messages)

        return {
            "summary": response.content,
            "next_action": "end"
        }

    def create_graph(self) -> StateGraph:
        workflow = StateGraph(ResearchState)

        workflow.add_node("analyze", self.analyze_query)
        workflow.add_node("search", self.search_documents)
        workflow.add_node("synthesize", self.synthesize_findings)

        workflow.add_edge("analyze", "search")
        workflow.add_edge("search", "synthesize")
        workflow.add_edge("synthesize", END)

        workflow.set_entry_point("analyze")

        return workflow.compile()

    def research(self, query: str) -> Dict[str, Any]:
        initial_state = ResearchState(
            query=query,
            documents=[],
            analysis="",
            summary="",
            next_action=""
        )

        graph = self.create_graph()
        final_state = graph.invoke(initial_state)

        return {
            "query": query,
            "analysis": final_state.get("analysis", ""),
            "documents": final_state.get("documents", []),
            "summary": final_state.get("summary", ""),
            "status": "completed"
        }
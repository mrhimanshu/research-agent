from typing import Dict, Any, List, TypedDict
from langchain.chat_models import ChatOpenAI
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from src.agents.research_agent import ResearchAgent
from src.rag.retrieval import RAGRetriever
from src.utils.config import settings

class CoordinatorState(TypedDict):
    user_query: str
    research_tasks: List[str]
    research_results: List[Dict[str, Any]]
    final_report: str
    status: str

class MultiAgentCoordinator:
    def __init__(self, rag_retriever: RAGRetriever):
        self.rag_retriever = rag_retriever
        self.research_agent = ResearchAgent(rag_retriever)
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.1,
            openai_api_key=settings.openai_api_key
        )

    def plan_research(self, state: CoordinatorState) -> Dict[str, Any]:
        user_query = state["user_query"]

        system_message = SystemMessage(content="""You are a research coordinator. Your job is to:
        1. Analyze the user's research question
        2. Break it down into specific, focused research tasks
        3. Create a list of research subtasks that can be executed independently
        4. Ensure comprehensive coverage of the topic

        Return a JSON list of specific research tasks.""")

        human_message = HumanMessage(content=f"""
        User Query: {user_query}

        Please break this down into 3-5 specific research tasks that will comprehensively address the user's question.
        Each task should be focused and actionable.

        Format your response as a JSON array of strings, like:
        ["Task 1 description", "Task 2 description", ...]
        """)

        messages = [system_message, human_message]
        response = self.llm.invoke(messages)

        try:
            import json
            tasks = json.loads(response.content.strip())
        except:
            # Fallback to simple parsing
            tasks = [user_query]

        return {
            "research_tasks": tasks,
            "status": "planned"
        }

    def execute_research(self, state: CoordinatorState) -> Dict[str, Any]:
        tasks = state["research_tasks"]
        results = []

        for task in tasks:
            print(f"Executing research task: {task}")
            result = self.research_agent.research(task)
            results.append(result)

        return {
            "research_results": results,
            "status": "researched"
        }

    def synthesize_report(self, state: CoordinatorState) -> Dict[str, Any]:
        user_query = state["user_query"]
        research_results = state["research_results"]

        combined_findings = ""
        for i, result in enumerate(research_results, 1):
            combined_findings += f"\n\n=== Research Task {i}: {result['query']} ===\n"
            combined_findings += f"Analysis: {result['analysis']}\n"
            combined_findings += f"Summary: {result['summary']}\n"

        system_message = SystemMessage(content="""You are a research report synthesizer. Your job is to:
        1. Combine findings from multiple research tasks
        2. Create a comprehensive, well-structured report
        3. Identify key insights and themes
        4. Address the original user question directly
        5. Provide actionable conclusions and recommendations

        Create a professional research report.""")

        human_message = HumanMessage(content=f"""
        Original Research Question: {user_query}

        Research Findings:
        {combined_findings}

        Please create a comprehensive research report that synthesizes all findings and directly addresses the user's question.
        """)

        messages = [system_message, human_message]
        response = self.llm.invoke(messages)

        return {
            "final_report": response.content,
            "status": "completed"
        }

    def create_workflow(self) -> StateGraph:
        workflow = StateGraph(CoordinatorState)

        workflow.add_node("plan", self.plan_research)
        workflow.add_node("research", self.execute_research)
        workflow.add_node("synthesize", self.synthesize_report)

        workflow.add_edge("plan", "research")
        workflow.add_edge("research", "synthesize")
        workflow.add_edge("synthesize", END)

        workflow.set_entry_point("plan")

        return workflow.compile()

    def process_query(self, user_query: str) -> Dict[str, Any]:
        initial_state = CoordinatorState(
            user_query=user_query,
            research_tasks=[],
            research_results=[],
            final_report="",
            status="starting"
        )

        workflow = self.create_workflow()
        final_state = workflow.invoke(initial_state)

        return {
            "user_query": user_query,
            "research_tasks": final_state.get("research_tasks", []),
            "research_results": final_state.get("research_results", []),
            "final_report": final_state.get("final_report", ""),
            "status": final_state.get("status", "completed")
        }
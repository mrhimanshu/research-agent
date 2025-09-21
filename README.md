# Multi-Agent Research Assistant

A sophisticated research assistant that uses OpenAI LLM, RAG (Retrieval-Augmented Generation), ChromaDB, and LangGraph to conduct comprehensive multi-agent research.

## Features

- **Multi-Agent Architecture**: Uses LangGraph to coordinate multiple research agents
- **RAG System**: Retrieval-Augmented Generation with ChromaDB for document storage
- **Document Ingestion**: Supports PDF, DOCX, TXT, MD files and web URLs
- **Interactive Interfaces**: Both command-line and Streamlit web interfaces
- **Intelligent Research Planning**: Breaks down complex queries into focused research tasks

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   User Query    │────│   Coordinator   │────│  Research Agent │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                │                        │
                       ┌─────────────────┐    ┌─────────────────┐
                       │  Task Planner   │    │  RAG Retriever  │
                       └─────────────────┘    └─────────────────┘
                                                        │
                                                ┌─────────────────┐
                                                │   ChromaDB      │
                                                │  Vector Store   │
                                                └─────────────────┘
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd research_agent
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Usage

### Command Line Interface

Run the main application:
```bash
python main.py
```

Options:
1. **Ingest Documents**: Add documents to the knowledge base
2. **Ask Research Question**: Perform multi-agent research
3. **Exit**: Close the application

### Streamlit Web Interface

Launch the web interface:
```bash
streamlit run streamlit_app.py
```

Features:
- Upload files (PDF, DOCX, TXT, MD)
- Add documents from URLs
- Multi-agent research queries
- Simple question-answering
- View document sources and metadata

## Example Usage

### 1. Ingest Documents

```python
from src.database.chroma_store import ChromaVectorStore
from src.rag.document_loader import DocumentLoader

# Initialize components
vector_store = ChromaVectorStore()
loader = DocumentLoader(vector_store)

# Ingest documents
sources = [
    "path/to/document.pdf",
    "https://example.com/article",
    "research_paper.docx"
]
loader.ingest_documents(sources)
```

### 2. Perform Research

```python
from src.agents.coordinator import MultiAgentCoordinator
from src.rag.retrieval import RAGRetriever

# Initialize research system
rag_retriever = RAGRetriever(vector_store)
coordinator = MultiAgentCoordinator(rag_retriever)

# Conduct research
result = coordinator.process_query("What are the latest developments in AI?")
print(result['final_report'])
```

## Project Structure

```
research_agent/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── research_agent.py      # Individual research agent
│   │   └── coordinator.py         # Multi-agent coordinator
│   ├── database/
│   │   ├── __init__.py
│   │   └── chroma_store.py        # ChromaDB vector store
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── document_loader.py     # Document ingestion
│   │   └── retrieval.py           # RAG retriever
│   └── utils/
│       ├── __init__.py
│       ├── config.py              # Configuration management
│       └── logger.py              # Logging utilities
├── data/                          # Data storage
├── docs/                          # Documentation
├── tests/                         # Test files
├── main.py                        # CLI application
├── streamlit_app.py              # Web interface
├── requirements.txt              # Dependencies
├── .env.example                  # Environment variables template
└── README.md                     # This file
```

## Configuration

Environment variables (`.env` file):

```env
OPENAI_API_KEY=your_openai_api_key_here
CHROMA_DB_PATH=./data/chroma_db
LOG_LEVEL=INFO
```

## Research Process

1. **Query Analysis**: The coordinator analyzes the user's question
2. **Task Planning**: Breaks down the query into specific research tasks
3. **Multi-Agent Research**: Each task is executed by a research agent
4. **Document Retrieval**: Agents search the knowledge base using RAG
5. **Synthesis**: All findings are combined into a comprehensive report

## Supported Document Types

- **Text files**: `.txt`, `.md`
- **PDF files**: `.pdf`
- **Word documents**: `.docx`
- **Web pages**: URLs starting with `http://` or `https://`

## Dependencies

- `openai`: OpenAI API integration
- `langchain`: LLM framework
- `langgraph`: Multi-agent workflows
- `chromadb`: Vector database
- `streamlit`: Web interface
- `pypdf`: PDF processing
- `python-docx`: Word document processing
- `beautifulsoup4`: Web scraping

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Troubleshooting

### Common Issues

1. **OpenAI API Key Error**:
   - Ensure your API key is set in the `.env` file
   - Check that the key is valid and has sufficient credits

2. **ChromaDB Permission Error**:
   - Ensure the data directory is writable
   - Check disk space availability

3. **Document Loading Error**:
   - Verify file paths are correct
   - Ensure supported file formats
   - Check internet connection for URLs

### Getting Help

1. Check the logs in the `logs/` directory
2. Ensure all dependencies are installed
3. Verify environment variables are set correctly
4. Check file permissions and disk space
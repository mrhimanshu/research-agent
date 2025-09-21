import os
from typing import List, Dict, Any
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import pypdf
import docx
from src.database.chroma_store import ChromaVectorStore

class DocumentLoader:
    def __init__(self, vector_store: ChromaVectorStore):
        self.vector_store = vector_store

    def load_text_file(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()

    def load_pdf(self, file_path: str) -> str:
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text

    def load_docx(self, file_path: str) -> str:
        doc = docx.Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text

    def load_url(self, url: str) -> str:
        response = requests.get(url)
        soup = BeautifulSoup(response.content, 'html.parser')

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()

        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)

        return text

    def load_documents(self, sources: List[str]) -> List[str]:
        documents = []

        for source in sources:
            try:
                if source.startswith(('http://', 'https://')):
                    content = self.load_url(source)
                    documents.append(content)
                elif os.path.isfile(source):
                    if source.endswith('.pdf'):
                        content = self.load_pdf(source)
                    elif source.endswith('.docx'):
                        content = self.load_docx(source)
                    elif source.endswith(('.txt', '.md')):
                        content = self.load_text_file(source)
                    else:
                        continue
                    documents.append(content)
                else:
                    print(f"Source not found or unsupported: {source}")
            except Exception as e:
                print(f"Error loading {source}: {str(e)}")

        return documents

    def ingest_documents(self, sources: List[str], metadatas: List[Dict[str, Any]] = None) -> List[str]:
        documents = self.load_documents(sources)

        if not metadatas:
            metadatas = [{"source": source} for source in sources]

        return self.vector_store.add_documents(documents, metadatas)
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter


class DocumentChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\#\# ", "\#\#\# ", "\#\#\#\#", "\n", "\t", ". ", " "],
            length_function=len,
        )

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        chunks = []
        for doc in documents:
            doc_chunks = self.splitter.split_text(doc["content"])
            for idx, chunk_text in enumerate(doc_chunks):
                chunks.append({
                    "content": chunk_text.strip(),
                    "metadata": {
                        "source_url": doc["url"],
                        "title": doc["title"],
                        "library": doc["library"],
                        "chunk_index": idx,
                        "total_chunks": len(doc_chunks),
                    }
                })
        return chunks
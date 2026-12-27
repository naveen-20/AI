# Data Processing....
# Importing Libraries

from langchain_community.document_loaders import TextLoader, PyPDFLoader, WebBaseLoader, PyPDFDirectoryLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List
from pathlib import Path
import hashlib

class DocumentProcessor:
    """Handle document loading and processing"""
    def __init__(self, chunk_size: int = 500, chunk_overlap: int=100):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk overlap must be smaller than chunk_size.")
        self.chunk_size= chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(chunk_overlap=chunk_overlap, chunk_size=chunk_size, add_start_index=True)

    def text_loader(self, folder_path: str| Path) -> List[Document]:
        self.path = folder_path
        loader = DirectoryLoader(path=self.path, glob= "*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True}, silent_errors=True)
        docs = loader.load()
        doc_list : List[Document] = []
        for doc in docs:
            src = Path(doc.metadata.get("source",""))
            raw_bytes = src.read_bytes() if src.exists() else doc.page_content.encode("utf-8")
            doc.metadata.update({"source_file": src.name,
                                "policy_name": src.stem,
                                "doc_hash256": hashlib.sha256(raw_bytes).hexdigest()})
            doc_list.append(doc)
        return doc_list

    def split_documents(self, docs) -> List[Document]:
        chunks = self.splitter.split_documents(docs)
        per_doc_count: dict[str, int] = {}
        for chunk in chunks:
            source_key = chunk.metadata.get("source_file", "")
            idx = per_doc_count.get(source_key, 0)
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["Chunk_id"] = f"{source_key} - {idx}"
            per_doc_count[source_key] = idx+1

        return chunks


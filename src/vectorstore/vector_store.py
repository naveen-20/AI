from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from langchain_core.documents import Document

class VectorStore:
    def __init__(self, embedding_model="sentence-transformers/all-mpnet-base-v2"):
        self.embedding_model = HuggingFaceEmbeddings(model_name=embedding_model)
        self.retriever = None

    def create_retriever(self, document: List[Document]):
        vector_store = FAISS.from_documents(document, embedding=self.embedding_model)
        self.retriever = vector_store.as_retriever(search_kwargs={"k":10})
        return self.retriever

    def retrieve(self, query:str) -> List[Document]:
        context = self.retriever.invoke(query)
        return context

from pydantic import BaseModel
from typing import List
from langchain_core.documents import Document


class State(BaseModel):
    question: str
    context: List[Document] = []
    answer: str

    

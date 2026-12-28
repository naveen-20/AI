from pydantic import BaseModel, Field
from typing import List
from langchain_core.documents import Document


class State(BaseModel):
    question: str
    context: List[Document] = Field(default_factory=list)
    answer: str = ""

    

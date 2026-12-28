import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv()

class Config:
    def __init__(self, llm_model="openai/gpt-oss-120b"):
        self.llm_model = llm_model
        
    def get_llm(self):
        os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
        llm = ChatGroq(model=self.llm_model, temperature=0)
        return llm

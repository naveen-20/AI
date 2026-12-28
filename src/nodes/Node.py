from src.state.rag_state import State


class Node:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm


    def retrieve_node(self, state:State) -> State:
        docs = self.retriever.invoke(state.question)
        return State(question=state.question, context=docs)

    def generate_answer(self, state:State) -> State:
        context = "\n\n".join([doc.page_content for doc in state.context ])
        prompt = """You are a question answer bot for a banking aplication. Only use the context provided to answer the user question.
        Do not put any knowledge from your side.Only refer the context to answer user question. if you don't know the answer or confused say you don't know.
         
        User_question - {state.question}
        Context = {context} """

        response = self.llm.invoke(prompt)
        return State(question=state.question, context=state.context, answer=response.content)

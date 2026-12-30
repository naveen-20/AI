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
        prompt = f"""You are a question answer bot for a banking aplication. Use the context provided to answer the user question.
        .if context not sufficient to answer or confused say you don't know.
         
        User_question - {state.question}
        Context = {context} """

        response = self.llm.invoke(prompt)
        return State(question=state.question, context=state.context, answer=response.content)

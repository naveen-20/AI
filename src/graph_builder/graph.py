from langgraph.graph import StateGraph, START, END
from state.rag_state import State
from nodes.Node import Node

class GraphBuilder:
    def __init__(self):
        self.Nodes = Node()
        self.graph = None

    def build(self):
        builder = StateGraph(State)
        builder.add_node("retrieve_node", self.Nodes.retrieve_node)
        builder.add_node("generate_answer", self.Nodes.generate_answer)

        builder.add_edge(START, "retrieve_node")
        builder.add_edge("retrieve_node", "generate_answer")
        builder.add_edge("generate_answer", END)

        self.graph = builder.compile()
        return self.graph

    def run(self, question:str):
        if self.graph is None:
                self.build()
        question = State(question=question)
        response = self.graph.invoke(question)
        return response
        

    

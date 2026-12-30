from src.config.config import Config
from src.document_ingestion.data_preprocessor import DocumentProcessor
from src.vectorstore.vector_store import VectorStore
from src.graph_builder.graph import GraphBuilder


def main():
    # Load configuration
    config = Config()
    llm = config.get_llm()

    # Initialize document processor and vector store
    document_processor = DocumentProcessor()
    vector_store = VectorStore()

    # Ingest documents and create vector store
    documents = document_processor.text_loader("/Users/naveenkumar/Documents/AI projects/Advance RAG/Document Search Project/AI/data/Text")
    docs = document_processor.split_documents(documents)
    retriever = vector_store.create_retriever(docs)

    # Build the graph
    graph_builder = GraphBuilder(llm=llm, retriever=retriever)
    graph = graph_builder.build()

    # Example question to run through the graph
    question = "How many days does the Bank have to send a written Adverse Action Notice after receiving a completed application, and how long does the applicant have to request reconsideration?"
    response = graph_builder.run(question=question)
    
    print("Response:", response.get("answer", "No answer generated."))
        

if __name__ == "__main__":
    main()





    
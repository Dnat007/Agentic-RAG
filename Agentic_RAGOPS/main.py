from config.config import validate_config,INDEX_DIR

from app.Rag.ingestion import DocumentIngestion
from app.Rag.embeddings import EmbeddingModel
from app.Rag.vector_store import VectorStoreManager
from app.Rag.retrieval import HybridRetriever
from app.Rag.reranker import DocumentReRanker
from app.Rag.generation import RAGGenerations

from app.Agent.graph import AgenticRag
from langchain_community.vectorstores import FAISS
from pathlib import Path
from app.cache.semantic_cache import SemanticCache

def main():
    validate_config()

    ingestion = DocumentIngestion()
    pdf_files = list(Path("Agentic_RAGOPS/data/raw").glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in data/raw")

    all_chunks = []

    for pdf_path in pdf_files:
        # print(f"Processing: {pdf_path.name}")
        chunks = ingestion.process_document(str(pdf_path))
        all_chunks.extend(chunks)

    print(f"Total chunks: {len(all_chunks)}")

    embedding_model = EmbeddingModel()
    embeddings = embedding_model.get_embedding()
    cache = SemanticCache(embeddings=embeddings)
    vectorstore_manager = VectorStoreManager(embeddings)

    if (INDEX_DIR / "index.faiss").exists():

        print("Loading existing FAISS index...")

        vectorstore = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True
        )

    else:

        print("Creating new FAISS index...")

        vectorstore = vectorstore_manager.create_vectorstore(
            chunks=all_chunks,
            save_path=str(INDEX_DIR)
        )

    retriever = HybridRetriever(chunks=all_chunks,vectorstore=vectorstore)
    reranker = DocumentReRanker()
    generator = RAGGenerations()

    
    agentic_rag = AgenticRag(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        semantic_cache= cache
    )

    print("\nAgentic RAG is ready!")

    while True:

        question = input("\nEnter your question (or type 'exit'): ")

        if question.strip().lower() == "exit":
            print("Exiting Agentic RAG...")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        result = agentic_rag.invoke(question)
        # print("\nFinal Answer:")
        # print(result["route"])

        # print("\nExecution Route:")
        # print(result["route"])

        if result["route"] == "rag":
            pass
            # print("\nRetrieved RAG Sources:")

            # for document in result["source_documents"]:
            #     print(document.metadata)

        else:
            print("\nFallback Tool Output:")
            print(result["tool_output"])


if __name__ == "__main__":
    main()
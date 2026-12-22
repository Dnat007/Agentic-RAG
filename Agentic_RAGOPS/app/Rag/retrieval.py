from langchain_community.retrievers import BM25Retriever

class HybridRetriever:

    def __init__(self, chunks, vectorstore, top_k=5, rrf_k=60):
        self.top_k = top_k
        self.rrf_k = rrf_k

        self.bm25_retriever = BM25Retriever.from_documents(chunks)
        self.bm25_retriever.k = top_k

        self.vector_retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k}
        )

    def hybrid_search(self, query):

        bm25_documents = self.bm25_retriever.invoke(query)
        vector_documents = self.vector_retriever.invoke(query)

        document_scores = {}

        # Apply RRF to BM25 results
        for rank, document in enumerate(bm25_documents):
            document_id = document.page_content
            score = 1 / (self.rrf_k + rank + 1)
            if document_id not in document_scores:
                document_scores[document_id] = {"document": document,"score": 0}

            document_scores[document_id]["score"] += score

        # Apply RRF to FAISS results
        for rank, document in enumerate(vector_documents):
            document_id = document.page_content
            score = 1 / (self.rrf_k + rank + 1)
            if document_id not in document_scores:
                document_scores[document_id] = {"document": document,"score": 0}

            document_scores[document_id]["score"] += score

        sorted_documents = sorted(
            document_scores.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return [ item["document"] for item in sorted_documents[:self.top_k] ]
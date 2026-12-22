import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

class VectorStoreManager:

    def __init__(self, embeddings):
        self.embeddings = embeddings

    def create_index(self):
        embedding_size = len(self.embeddings.embed_query("test"))
        index = faiss.IndexHNSWFlat(embedding_size, 32)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
        return index

    def create_vectorstore(self, chunks, save_path=None):

        index = self.create_index()
        vectorstore = FAISS(
            embedding_function=self.embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={}
        )

        vectorstore.add_documents(chunks)

        if save_path:
            vectorstore.save_local(save_path)

        print("FAISS HNSW vector store created successfully.")
        return vectorstore

    def create_filtered_vectorstore(self, filtered_chunks):

        index = self.create_index()
        filtered_vectorstore = FAISS(
            embedding_function=self.embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={}
        )

        filtered_vectorstore.add_documents(filtered_chunks)
        print("Filtered FAISS vector store created successfully.")
        return filtered_vectorstore
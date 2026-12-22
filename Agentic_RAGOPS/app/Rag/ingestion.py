from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from config.config import CHUNK_OVERLAP, CHUNK_SIZE

class DocumentIngestion:
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size = CHUNK_SIZE,
                                                            chunk_overlap = CHUNK_OVERLAP)
        
    def load_documents(self,pdf_path):
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        return documents
    
    def split_documents(self,documents):
        chunk  = self.text_splitter.split_documents(documents)
        return chunk
    
    def add_metadata(self,chunks):
        for chunk in chunks:
            chunk.metadata["document_type"] = "research paper"
            chunk.metadata["source_name"] = os.path.basename(chunk.metadata.get("source",""))
            
        return chunks
    
    def process_document(self,pdf_path):
        documents = self.load_documents(pdf_path)
        chunks = self.split_documents(documents)
        chunks = self.add_metadata(chunks)
        
        return chunks
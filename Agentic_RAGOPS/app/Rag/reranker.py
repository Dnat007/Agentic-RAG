from sentence_transformers import CrossEncoder
from config.config import RERANKER_MODEL


class DocumentReRanker:
    
    def __init__(self):
        self.reranker = CrossEncoder(RERANKER_MODEL)
        
    def reranker_documents(self,query,documents,top_k = 3):
        # create pair 
        pairs = [
            [query, document.page_content] for document in documents
        ]
        
        scores = self.reranker.predict(pairs)
        ranked_result = sorted(zip(documents,scores),
                               key = lambda item : item[1],
                               reverse = True)
        
        return [document for document, score in ranked_result[:top_k]]
from langchain_openai import OpenAIEmbeddings
from config.config import OPENAI_API_KEY,EMBEDDING_MODEL

class EmbeddingModel:
    def __init__(self):
        self.embedding = OpenAIEmbeddings(api_key=OPENAI_API_KEY,
                                          model = EMBEDDING_MODEL)
        
    def get_embedding(self):
        return self.embedding
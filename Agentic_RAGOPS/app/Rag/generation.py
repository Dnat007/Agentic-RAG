from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.config import LLM_MODEL, OPENAI_API_KEY

class RAGGenerations:
    
    def __init__(self):
        self.llm = ChatOpenAI(api_key=OPENAI_API_KEY,
                              model = LLM_MODEL, temperature=0.25)
        
        self.prompt = self.create_prompt()
        self.rag_chain = (self.prompt | self.llm | StrOutputParser())
        
        
    def format_context(self,documents):
        context_parts = []

        for number, document in enumerate(documents, start=1):
            source = document.metadata.get("source_name","Unknown source")
            page = document.metadata.get("page","Unknown page")
            
            context_parts.append(
                f"[Source {number} | {source} | Page {page}]\n"
                f"{document.page_content}"
            )

        return "\n\n".join(context_parts)
    
    
    def create_prompt(self):
        template = """
        You are a helpful assistant.

        Answer the question using only the context given below. Explain the answer in simple and clear language.
        If the answer is not available in the context, say that the document does not provide this information.
        Context:
        {context}
        Question:
        {question}

        Answer:
        """
        return ChatPromptTemplate.from_template(template)
    
    
    def generate_answer(self, question, documents):
        context = self.format_context(documents)

        print("\nFinal Answer:\n")

        response = ""

        for chunk in self.rag_chain.stream({
            "context": context,
            "question": question
        }):
            print(chunk, end="", flush=True)
            response += chunk

        print("\n")

        return response
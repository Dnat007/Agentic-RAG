import json, re
from langgraph.graph import StateGraph,START, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from config.config import OPENAI_API_KEY, LLM_MODEL
from app.Agent.state import AgentState
from app.Agent.tools import Fallbackstools


class AgenticRag:
    
    def __init__(self,retriever,reranker,generator,semantic_cache):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.semantic_cache = semantic_cache
        
        
        self.tools = Fallbackstools()
        self.llm = ChatOpenAI(api_key=OPENAI_API_KEY,model = LLM_MODEL)
        self.parser  = StrOutputParser()
        self.workflow = self.build_graph()
        
    def rag_retrieval_node(self,state):
        
        documents = self.retriever.hybrid_search(state["question"])
        
        reranked_documents = self.reranker.reranker_documents(query=state["question"],documents=documents,)
        
        context = self.generator.format_context(reranked_documents)
        print("retrieval part of rag is completed till here ")
        return {
            "retrieved_documents": reranked_documents,
            "context": context,
            "source_documents": reranked_documents
        }
        
    # now check whether the ans is present in my vecctor db or not 
    def sufficienty_check(self,state):
        check_prompt = ChatPromptTemplate.from_template(
            """ Decide whether the context contains enough relevant information to answer the user's question accurately.
                Return only YES or NO. Do not answer the question.

                Context:
                {context}
                Question:
                {question}
                Decision:"""
            )

        decision = (check_prompt | self.llm | self.parser).invoke({
            "context": state["context"],
            "question": state["question"]
        })

        sufficient = decision.strip().lower().startswith("yes")
        print("RAG context sufficient:", sufficient)
        
        return {"rag_sufficient": sufficient}
    
    # Conditional Routing
    def route_after_rag(self, state):
        if state["rag_sufficient"]:
            return "rag_answer"

        return "tool_decision"
    
    
    # RAG Answer
    def rag_answer_node(self, state):
        cache_answer = self.semantic_cache.search(state['question'])
        if cache_answer is not None:
            print("cache hit")
            return {
            "route": "rag",
            "answer": cache_answer
            }  
        
        answer = self.generator.generate_answer(
            question=state["question"],
            documents=state["retrieved_documents"]
        )
        
        self.semantic_cache.store(state["question"],answer)

        return {"route": "rag",
                "answer": answer}
    
    # tool decision takes place
    def tool_decision_node(self, state):

        decision_prompt = ChatPromptTemplate.from_template(
        """You are a tool-selection assistant. Select exactly ONE tool.
        Available tools:

        1. financial_calculator:
        Use for SIP, compound interest, investment growth and future-value calculations.

        2. internet_search:
        Use for current information, general knowledge and external facts.

        Return ONLY valid JSON in this format:
        {{
        "tool": "financial_calculator" or "internet_search",
        "calculation_type": "sip" or "compound_interest" or null,
        "monthly_investment": number or null,
        "principal": number or null,
        "years": number or null,
        "annual_return": number or null
        }}

        Rules:
        - Extract numbers from the user's question carefully.
        - Convert lakh to its numeric value (1 lakh = 100000).
        - annual_return must be a percentage number.
        - Do not invent missing parameters. Use null.
        - For SIP, extract monthly_investment, years and annual_return.
        - For compound interest, extract principal, years and annual_return.
        - Select only one tool.

        User question:
        {question}

        JSON:"""
        )

        raw_decision = ( decision_prompt | self.llm | self.parser).invoke({
            "question": state["question"]
        })

        raw_decision = re.sub(r"```(?:json)?|```","",raw_decision).strip()
        decision = json.loads(raw_decision)

        if decision.get("tool") not in ["financial_calculator","internet_search"]:
            raise ValueError("Unsupported tool selected.")

        print("Selected fallback tool:", decision["tool"])

        return {
            "route": decision["tool"],
            "tool_input": decision
        }

    # Node 5: Execute Selected Tool
    def execute_selected_tool_node(self, state):

        decision = state["tool_input"]

        if decision["tool"] == "financial_calculator":

            tool_output = self.tools.financial_calculator(
                calculation_type=decision.get("calculation_type"),
                monthly_investment=decision.get("monthly_investment"),
                principal=decision.get("principal"),
                years=decision.get("years"),
                annual_return=decision.get("annual_return")
            )

        else:
            tool_output = self.tools.internet_search(state["question"])
        return {"tool_output": tool_output}

    # Node 6: Tool Answer
    def tool_answer_node(self, state):
        print("INSIDE TOOL ANSWER NODE")

        answer_prompt = ChatPromptTemplate.from_template(
            """ Answer the user's question using the selected tool output. If the tool output asks for missing information,
                ask the user for it. For internet search results, include source URLs.
                Do not invent facts that are not present in the tool output.
                Question:
                {question}
                Tool output:
                {tool_output}
                Answer:"""
        )

        answer_chain = answer_prompt | self.llm | self.parser

        print("\nFinal Answer:\n")

        answer = ""

        for chunk in answer_chain.stream({
            "question": state["question"],
            "tool_output": state["tool_output"]
        }):
            print(chunk, end="", flush=True)
            answer += chunk

        print("\n")

        return {
            "route": state["route"],
            "answer": answer
        }

    def build_graph(self):

        workflow = StateGraph(AgentState)
        workflow.add_node("rag_retrieval",self.rag_retrieval_node)
        workflow.add_node("sufficiency_check",self.sufficienty_check)
        workflow.add_node("rag_answer",self.rag_answer_node)

        workflow.add_node("tool_decision",self.tool_decision_node)
        workflow.add_node("execute_tool",self.execute_selected_tool_node)
        workflow.add_node("tool_answer",self.tool_answer_node)
        workflow.add_edge(START,"rag_retrieval")

        workflow.add_edge("rag_retrieval","sufficiency_check")
        workflow.add_conditional_edges("sufficiency_check",self.route_after_rag,
            {
                "rag_answer": "rag_answer",
                "tool_decision": "tool_decision"
            }
        )

        workflow.add_edge("rag_answer",END) 
        workflow.add_edge("tool_decision","execute_tool")
        workflow.add_edge("execute_tool","tool_answer")
        workflow.add_edge("tool_answer",END)

        return workflow.compile()

    # Run Agent
    def invoke(self, question):
        # cache_answer = self.semantic_cache.search(question)
        
        # if cache_answer is not None:
        #     print("cache found")
        #     print(cache_answer)
            
        #     return {
        #         "question": question,
        #         "answer": cache_answer,
        #         "route": "semantic_cache",
        #         "retrieved_documents": [],
        #         "source_documents": [],
        #         "tool_output": ""
        #     }
            
        # print('cache miss')         
            
        initial_state = {
            "question": question,
            "retrieved_documents": [],
            "context": "",
            "rag_sufficient": False,
            "route": "",
            "tool_input": {},
            "tool_output": "",
            "answer": "",
            "source_documents": []
        }

        result =self.workflow.invoke(initial_state)
        # self.semantic_cache.store(question=question,answer=result["answer"])
        return result
# Node = What to do 
# edge = What to do next 
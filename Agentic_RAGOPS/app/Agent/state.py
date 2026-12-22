from typing import List, TypedDict

class AgentState(TypedDict):
    question: str
    retrieved_documents :List
    context : str
    rag_sufficient : bool
    route : str
    tool_input : dict
    tool_output: str
    answer : str
    source_documents : List
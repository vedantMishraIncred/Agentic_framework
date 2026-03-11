from typing import TypedDict, Optional, Dict, Annotated
import operator
import pandas as pd

class AgentState(TypedDict):
    # --- The Central Blackboard ---
    kb_tables_columns: str
    kb_sql_examples: str
    kb_generated_knowledge: str
    
    # --- Execution & Routing State ---
    user_query: str
    active_agent: str             
    target_agent: str             
    internal_message: str         
    
    # --- Query & Data State ---
    sql_code: str
    raw_results: Optional[pd.DataFrame]
    additional_queries: Dict[str, str]
    additional_results: Dict[str, pd.DataFrame]
    
    # --- Validation & QA Loop ---
    mape_score: Optional[float]
    qa_status: str
    correction_plan: str
    final_answer: str
    
    # --- Telemetry & Guardrails ---
    total_tokens: Annotated[int, operator.add] 
    loop_count: int

    # --- Context & HitL Variables ---
    chat_history: str 
    execute_query: bool

    # --- Stores Databricks error ---
    execution_error: str

    # --- Token count for Finder per question ---
    finder_tokens: int
    
    from typing import TypedDict
    
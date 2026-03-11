from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from state import AgentState
from agents import (
    orchestrator_node, general_node, finder_node, sql_writer_node, 
    analyst_node, checker_node, educator_node
)

# --- DYNAMIC ROUTING LOGIC ---
# Now these just return simple text strings, and the maps below handle the rest!
def route_orchestrator(state: AgentState):
    route = state.get("active_agent")
    if route == "STATUS": return "General"
    if route == "FINDER": return "Finder"
    if route == "SQL_WRITER": return "SQL_Writer"
    if route == "ANALYST": return "Analyst"
    return "General"  # GENERAL and any unexpected value

def route_general(state: AgentState):
    if state.get("active_agent") == "STATUS": return "Finder"
    return state.get("target_agent", "END")

def route_finder(state: AgentState):
    if state.get("active_agent") == "STATUS": return "SQL_Writer"
    return state.get("target_agent", "Checker")

def route_writer(state: AgentState):
    if state.get("active_agent") == "STATUS": return "Analyst"
    return state.get("target_agent", "Checker")

def route_analyst(state: AgentState):
    if state.get("active_agent") == "STATUS": return "Checker"
    return state.get("target_agent", "Checker")

def route_checker(state: AgentState):
    if state.get("active_agent") == "STATUS": return "Educator"
    return state.get("target_agent", "Educator")

def route_educator(state: AgentState):
    if state.get("active_agent") == "STATUS": return "END"
    return state.get("target_agent", "END")

def build_graph():
    builder = StateGraph(AgentState)
    
    # Register all agent nodes
    builder.add_node("Orchestrator", orchestrator_node)
    builder.add_node("General", general_node)
    builder.add_node("Finder", finder_node)
    builder.add_node("SQL_Writer", sql_writer_node)
    builder.add_node("Analyst", analyst_node)
    builder.add_node("Checker", checker_node)
    builder.add_node("Educator", educator_node)
    
    builder.set_entry_point("Orchestrator")
    
    # 🛠️ THE FIX: Explicitly mapping the strings to the actual nodes/END constant
    builder.add_conditional_edges(
        "Orchestrator",
        route_orchestrator,
        {"General": "General", "Finder": "Finder", "SQL_Writer": "SQL_Writer", "Analyst": "Analyst"}
    )
    
    builder.add_conditional_edges(
        "General", 
        route_general,
        {"Finder": "Finder", "END": END}
    )
    
    builder.add_conditional_edges(
        "Finder", 
        route_finder,
        {"SQL_Writer": "SQL_Writer", "Checker": "Checker", "END": END}
    )
    
    builder.add_conditional_edges(
        "SQL_Writer", 
        route_writer,
        {"Analyst": "Analyst", "Checker": "Checker", "END": END}
    )
    
    builder.add_conditional_edges(
        "Analyst", 
        route_analyst,
        {"Checker": "Checker", "END": END}
    )
    
    builder.add_conditional_edges(
        "Checker", 
        route_checker,
        {"Educator": "Educator", "END": END}
    )
    
    builder.add_conditional_edges(
        "Educator", 
        route_educator,
        {"SQL_Writer": "SQL_Writer", "END": END}
    )
    
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)
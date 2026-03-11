from graph import build_graph

def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": "databricks-session-prod"}}
    
    print("\n🚀 Multi-Agent Databricks System Initialized. Type 'exit' to quit.")
    
    while True:
        user_input = input("\n🧑‍💻 You: ")
        if user_input.lower() in ['quit', 'exit']:
            break
            
        # Snapshot session token total BEFORE this request (operator.add accumulates across requests)
        pre_state = graph.get_state(config)
        tokens_before = pre_state.values.get("total_tokens", 0) if pre_state and pre_state.values else 0

        initial_state = {
            "user_query": user_input,
            "loop_count": 0
        }

        for event in graph.stream(initial_state, config=config):
            for node, state_updates in event.items():
                if 'internal_message' in state_updates and state_updates['internal_message']:
                    print(f"   [{node} -> {state_updates.get('target_agent', 'END')}]: {state_updates['internal_message']}")

        final_state = graph.get_state(config).values
        if final_state.get('final_answer'):
            print(f"\n🤖 Final Answer:\n{final_state['final_answer']}")
        elif final_state.get('sql_code'):
            print(f"\n💻 Final Validated SQL:\n{final_state['sql_code']}")

        request_tokens = final_state.get("total_tokens", 0) - tokens_before
        print(f"\n🪙 Tokens Used (this request): {request_tokens}")

if __name__ == "__main__":
    main()
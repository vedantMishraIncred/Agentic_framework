import os
import json
import time
from google import genai
from google.genai import types
from state import AgentState
from tools import (
    execute_databricks_sql,
    fetch_knowledge_from_databricks,
    append_learning_to_databricks,
    get_google_search_tool,
    search_catalog_tables,
    fetch_specific_table_schemas,
    fetch_live_important_schemas
)

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
MODEL_ID = "gemini-3.1-pro-preview"

# FIX 1 & 7: Catalog path read from env — one change propagates everywhere
DATABRICKS_CATALOG = os.getenv("DATABRICKS_CATALOG", "catalog_2024.kinesis_los")

# FIX 4: Module-level cache for Step 2 schema — avoids a live DB call on every query
# ts=0.0 ensures the cache is always cold on startup, so IMPORTANT_TABLES changes are picked up immediately
_schema_cache: dict = {"data": None, "ts": 0.0}
SCHEMA_CACHE_TTL = 300  # seconds

# --- SYSTEM INSTRUCTIONS ---
ORCHESTRATOR_SYS = "You are the Lead Router. Route user requests to the correct agent strictly based on the conversation history and current intent."
GENERAL_SYS = "You are a polite AI handling general chat and live web searches."

# FIX 1: Dedicated system instruction for the prep step
PREP_SYS = (
    "You are a search query pre-processor. Extract explicit table names and a core "
    "business keyword from the conversation. If no table name was explicitly stated "
    "by the user, return an empty list. Also determine whether the user is searching "
    "for a TABLE NAME ('table') or a COLUMN/FIELD NAME ('column'). "
    "Default to 'table' if unclear. Never use placeholder or example values. "
    "Output only JSON."
)

FINDER_SYS = """You evaluate Databricks schemas based on the USER'S FULL CONVERSATION HISTORY.
RULES:
1. NEVER fabricate tables/columns. Use ONLY the provided schema.
2. Rely heavily on column 'Desc' (comments) and data types.
3. If the user is answering a clarification question (e.g., "yes", "use that one"), map their answer to the correct column you previously suggested.
4. SCHEMA QUESTIONS: If the user ONLY wants to know about the schema, table names, or column names (NO data extraction needed), set status to 'SCHEMA_ONLY'. Write the explanation in 'final_answer'.
5. DATA QUESTIONS: If columns are perfectly found for a query, status: 'FOUND'. You MUST provide the FULLY QUALIFIED table name in kb_tables_columns.
6. AMBIGUITY: If multiple columns match and it is ambiguous, status: 'AMBIGUOUS' and write a clarification_question.
7. DATE AMBIGUITY (STRICT): If the query requires filtering by a time period (month, year, date range, specific date) AND the schema contains MORE THAN ONE date or epoch column — across ANY and ALL tables in the provided schema — that could logically serve as that filter, you MUST set status to 'AMBIGUOUS'. Scan EVERY table in the schema context, not just the primary one. List EVERY RELAVANT candidate date/epoch column by its column name in the clarification_question. Do NOT silently pick one.
8. MISSING: If data is entirely missing, status: 'NOT_FOUND'.
Output JSON: {"status": "FOUND"|"SCHEMA_ONLY"|"AMBIGUOUS"|"NOT_FOUND", "kb_tables_columns": "...", "clarification_question": "...", "final_answer": "..."}"""

# FIX 7: WRITER_SYS uses DATABRICKS_CATALOG — no more hardcoded catalog string
WRITER_SYS = f"""You are a Principal Databricks Spark SQL Engineer. Write optimized Databricks SQL strictly on the schema provided by Finder.
CRITICAL RULES:
1. FULL NAMESPACE: ALWAYS use fully qualified table names in the FROM clause: `{DATABRICKS_CATALOG}.<table_name>`.
2. DATES: Databricks expects dates as 'YYYY-MM-DD'. If a STRING column is 'DD/MM/YYYY', you MUST use `try_to_date(column_name, 'dd/MM/yyyy')` to handle empty strings gracefully without failing.
3. Restricted to READ-ONLY queries. The ONLY exception is `{DATABRICKS_CATALOG}.agent_learnings`.
Always output ONLY a raw JSON object."""

ANALYST_SYS = "You are a Data Analyst. Summarize the raw data into business insights and route to Checker."
CHECKER_SYS = "You are a QA Engineer. Evaluate the Draft Answer, SQL, or Data. Output PASS or FAIL."
EDUCATOR_SYS = "You are the final Gatekeeper. If QA PASSES, finalize the user's answer. If QA FAILS, write a correction plan and route back to SQL_Writer. CRITICAL RULE ON DATABRICKS SUGGESTIONS: Databricks often provides a suggestion in the error message. Use it for your first correction. HOWEVER, if you have already tried the suggestion and it threw the exact same error, YOU MUST ABANDON the suggestion and try a completely different approach. Do not loop the same failed code."


def _check_token_limit(current_tokens: int) -> bool:
    return current_tokens > 40000


# FIX 6: Sliding window on chat_history — prevents unbounded token growth
def _trim_history(history: str, max_lines: int = 40) -> str:
    """Keep only the last max_lines non-empty turns to cap context size."""
    lines = [l for l in history.split('\n') if l.strip()]
    if len(lines) <= max_lines:
        return history
    return "[...earlier history trimmed...]\n" + "\n".join(lines[-max_lines:])


# FIX 4: Cache wrapper — Step 2 schema is fetched from Databricks at most once per 5 minutes
def _get_cached_important_schemas() -> str:
    now = time.time()
    if _schema_cache["data"] is None or (now - _schema_cache["ts"]) > SCHEMA_CACHE_TTL:
        _schema_cache["data"] = fetch_live_important_schemas()
        _schema_cache["ts"] = now
        print("🔎 Finder: Step 2 schema cache refreshed from Databricks.")
    return _schema_cache["data"]


def _safe_json_parse(text: str) -> dict:
    try:
        clean_text = text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean_text)
        if isinstance(parsed, list): return parsed[0] if parsed else {}
        return parsed if isinstance(parsed, dict) else {}
    except Exception as e:
        print(f"⚠️ JSON Parsing Error bypassed: {e}")
        return {}


def _call_gemini_with_retry(prompt: str, config_kwargs: dict, retries: int = 3):
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs)
            )
        except Exception as e:
            if attempt == retries - 1:
                print(f"🛑 Critical API Failure after {retries} attempts: {e}")
                raise e
            print(f"⚠️ Network connection dropped by firewall. Retrying ({attempt + 1}/{retries})...")
            time.sleep(2)


def orchestrator_node(state: AgentState) -> dict:
    print("🧭 Orchestrator: Analyzing intent...")
    history = state.get("chat_history", "")
    # FIX 6: Trim before storing so history never grows unboundedly
    current_history = _trim_history(history + f"\nUser: {state['user_query']}")
    prompt = f"""
    Past Conversation:
    {history}

    Current User Input: '{state['user_query']}'

    Based on the full conversation history, route to EXACTLY ONE target:
    - STATUS: User is asking if agents are online.
    - GENERAL: Greetings, real-world questions, or web searches unrelated to internal data.
    - FINDER: Use this when:
        (a) It is a new data question needing schema or column discovery.
        (b) The user is answering a clarification question (e.g. "which column/date/table to use") — this still needs Finder to resolve the schema before SQL can be written.
        (c) No SQL query has been successfully generated yet in this conversation.
    - SQL_WRITER: Use ONLY when a complete SQL query was already successfully generated or shown earlier in this conversation AND the user is now asking to view, re-run, or modify that specific existing query.
    - ANALYST: User wants a business summary or trend analysis of data that was already fetched in this conversation.

    Output ONE word.
    """
    response = _call_gemini_with_retry(prompt=prompt, config_kwargs={"temperature": 0.0, "system_instruction": ORCHESTRATOR_SYS})
    route = response.text.strip().upper()

    tokens = response.usage_metadata.total_token_count if response.usage_metadata else 0
    updates = {
        "active_agent": route,
        "chat_history": current_history,
        "total_tokens": tokens,
        "finder_tokens": 0
    }
    if route == "STATUS":
        updates["final_answer"] = "🧭 Orchestrator: Online and routing! 🟢\n"
    elif route in ("SQL_WRITER", "ANALYST"):
        print(f"🧭 Orchestrator: Follow-up detected → routing directly to {route}.")
    return updates


def general_node(state: AgentState) -> dict:
    if state.get("active_agent") == "STATUS": return {"final_answer": state.get("final_answer", "") + "💬 General: Chat interface active! 🟢\n"}

    print("💬 General Agent: Consulting knowledge...")
    prompt = f"Chat History: {state.get('chat_history', '')}\nUser said: '{state['user_query']}'"
    response = _call_gemini_with_retry(prompt=prompt, config_kwargs={"system_instruction": GENERAL_SYS, "tools": [get_google_search_tool()]})

    tokens = response.usage_metadata.total_token_count if response.usage_metadata else 0
    # FIX 6: Trim on write
    history = _trim_history(state.get("chat_history", "") + f"\nAI: {response.text}")
    return {
        "final_answer": response.text,
        "target_agent": "END",
        "total_tokens": tokens,
        "chat_history": history
    }


def finder_node(state: AgentState) -> dict:
    if state.get("active_agent") == "STATUS": return {"final_answer": state.get("final_answer", "") + "🔎 Finder: Connected to REST Metadata! 🟢\n"}

    print("🔎 Finder: Initiating 3-Step Search Protocol...")
    current_tokens = state.get("finder_tokens", 0)
    query = state['user_query']
    chat_history = state.get('chat_history', '')

    # FIX 1 & 2: Added PREP_SYS + empty-list default in the JSON template (not "table_name_here")
    prep_prompt = f"""
    Chat History:
    {chat_history}

    Current Query: '{query}'

    Analyze the full conversation to understand the actual data the user needs.
    1. Extract any exact table names explicitly stated by the user. Return [] if none were mentioned.
    2. Provide a single core search keyword representing the main business entity needed.
    Output JSON: {{"explicit_tables": [], "search_keyword": "", "search_type": "table"}}
    """
    prep_resp = _call_gemini_with_retry(
        prompt=prep_prompt,
        config_kwargs={"response_mime_type": "application/json", "system_instruction": PREP_SYS}
    )
    current_tokens += prep_resp.usage_metadata.total_token_count if prep_resp.usage_metadata else 0
    prep_data = _safe_json_parse(prep_resp.text)

    # FIX 2: Filter out any placeholder values the LLM might echo from the prompt example
    _PLACEHOLDERS = {"table_name_here", "keyword", ""}
    explicit_tables = [
        t for t in prep_data.get("explicit_tables", [])
        if isinstance(t, str) and t.strip().lower() not in _PLACEHOLDERS
    ]
    keyword = prep_data.get("search_keyword", "").strip()
    search_type = prep_data.get("search_type", "table").strip().lower()
    if search_type not in ("table", "column"):
        search_type = "table"

    decision = None
    step_taken = 0

    # FIX 5: Pure function — returns (result, tokens_used), no nonlocal mutation
    def evaluate_schema(schema_text: str, step_name: str) -> tuple[dict, int]:
        if not schema_text or "Schema not found" in schema_text or "No tables found" in schema_text:
            return {"status": "NOT_FOUND"}, 0

        eval_prompt = f"""
        Chat History:
        {chat_history}

        Current Query: '{query}'

        Schema Context ({step_name}):
        {schema_text}

        Based on the FULL conversation context, map the required columns or answer schema-only questions. Ensure you pass the all fully qualified table name if status is FOUND.
        Output JSON.
        """
        resp = _call_gemini_with_retry(prompt=eval_prompt, config_kwargs={"response_mime_type": "application/json", "system_instruction": FINDER_SYS})
        tokens_used = resp.usage_metadata.total_token_count if resp.usage_metadata else 0
        return _safe_json_parse(resp.text), tokens_used

    # --- STEP 1: EXPLICIT TABLES ---
    if explicit_tables and not _check_token_limit(current_tokens):
        print(f"🔎 Finder: Step 1 - Checking {len(explicit_tables)} explicitly mentioned table(s)...")
        result, tokens_used = evaluate_schema(fetch_specific_table_schemas(explicit_tables), "Explicitly Mentioned Tables")
        current_tokens += tokens_used
        if result.get("status") in ["FOUND", "AMBIGUOUS", "SCHEMA_ONLY"]:
            decision = result
            step_taken = 1

    # --- STEP 2: IMPORTANT TABLES (FIX 4: served from cache) ---
    if not decision and not _check_token_limit(current_tokens):
        print("🔎 Finder: Step 2 - Checking IMPORTANT_TABLES...")
        result, tokens_used = evaluate_schema(_get_cached_important_schemas(), "Important Core Tables")
        current_tokens += tokens_used
        if result.get("status") in ["FOUND", "AMBIGUOUS", "SCHEMA_ONLY"]:
            decision = result
            step_taken = 2

    # --- STEP 3: DEEP DIVE ALL SCHEMAS IN catalog_2024 ---
    if not decision and keyword and not _check_token_limit(current_tokens):
        print(f"🔎 Finder: Step 3 - Scanning all schemas in catalog_2024 (search_type='{search_type}', keyword='{keyword}')...")
        result, tokens_used = evaluate_schema(
            search_catalog_tables(keyword, search_type=search_type, catalog="catalog_2024"),
            "Catalog Deep Dive"
        )
        current_tokens += tokens_used
        if result.get("status") in ["FOUND", "AMBIGUOUS", "SCHEMA_ONLY"]:
            decision = result
            step_taken = 3

    # --- HANDLE RESULTS ---
    # FIX 3: total_tokens now included in ALL return paths
    if _check_token_limit(current_tokens):
        print("🛑 Finder: 40k Token Limit Exceeded. Halting search.")
        return {
            "final_answer": "I wasn't able to complete the search — the schema lookup used too many tokens. Please try a more specific query.",
            "target_agent": "END",
            "finder_tokens": current_tokens,
            "total_tokens": current_tokens
        }

    if not decision:
        print("🔎 Finder: Data not found after all 3 steps.")
        return {
            "final_answer": "I could not find any relevant tables or columns in the catalog matching your request.",
            "target_agent": "END",
            "finder_tokens": current_tokens,
            "total_tokens": current_tokens
        }

    if decision.get("status") == "AMBIGUOUS":
        print("🔎 Finder: Ambiguity detected. Halting to ask user for clarification.")
        question = decision.get("clarification_question", "Multiple columns match your request. Please clarify exactly which data point you need.")
        # FIX 6: Trim on write
        history = _trim_history(state.get("chat_history", "") + f"\nAI: {question}")
        return {
            "final_answer": question,
            "target_agent": "END",
            "finder_tokens": current_tokens,
            "total_tokens": current_tokens,
            "chat_history": history
        }

    if decision.get("status") == "SCHEMA_ONLY":
        print("🔎 Finder: Schema-only request detected. Bypassing SQL Writer.")
        return {
            "target_agent": "Checker",
            "final_answer": decision.get("final_answer", ""),
            "finder_tokens": current_tokens,
            "total_tokens": current_tokens
        }

    print(f"✅ Finder: Columns successfully identified in Step {step_taken}!")
    return {
        "target_agent": "SQL_Writer",
        "kb_tables_columns": decision.get("kb_tables_columns", ""),
        "finder_tokens": current_tokens,
        "total_tokens": current_tokens
    }


def sql_writer_node(state: AgentState) -> dict:
    if state.get("active_agent") == "STATUS": return {"final_answer": state.get("final_answer", "") + "✍️ Writer: SQL Engine primed! 🟢\n"}

    print("✍️ Writer: Drafting SQL...")
    # Safeguard: if no schema context AND no previous SQL, we have nothing to work with.
    # This catches any mis-routing before wasting tokens on hallucinated table names.
    if not state.get("kb_tables_columns") and not state.get("sql_code"):
        print("⚠️ Writer: No schema context or previous SQL found. Cannot generate query safely.")
        return {
            "final_answer": "I don't have enough context to write a query. Please describe what data you need and I'll look up the schema first.",
            "target_agent": "END",
            "execution_error": ""
        }

    prompt = f"""
    Chat History: {state.get('chat_history', 'None')}
    Current Query: '{state['user_query']}'
    Schema Context (Table, Column, Type, Comment): {state.get('kb_tables_columns', 'None')}
    Previously Generated SQL: {state.get('sql_code', 'None')}
    Correction Plan: {state.get('correction_plan', 'None')}

    1. Write or reuse SQL. If the user only wants to see a previously generated query, reuse it from 'Previously Generated SQL'.
    2. Intent Check: Did the user ask you to JUST write/show the query (not run it)? Set "execute_query": false. Otherwise true.
    3. Strict Routing:
       - By default, set "target_agent": "Checker". Use this for ALL standard queries, aggregations, counts, and lists.
       - ONLY set "target_agent": "Analyst" if the user EXPLICITLY asks for a business summary, trends, or complex data analysis.

    Output JSON: {{"target_agent": "...", "new_sql_code": "...", "execute_query": true, "final_answer": "..."}}
    """
    response = _call_gemini_with_retry(prompt=prompt, config_kwargs={"temperature": 0.2, "response_mime_type": "application/json", "system_instruction": WRITER_SYS})
    decision = _safe_json_parse(response.text)

    tokens = response.usage_metadata.total_token_count if response.usage_metadata else 0
    updates = {
        "target_agent": decision.get("target_agent", "Checker"),
        "execute_query": decision.get("execute_query", True),
        "total_tokens": tokens
    }
    if decision.get("final_answer"): updates["final_answer"] = decision["final_answer"]

    if decision.get("new_sql_code"):
        sql_code = decision["new_sql_code"]
        updates["sql_code"] = sql_code

        if updates["execute_query"]:
            print("✍️ Writer: Executing via REST API...")
            df, error_msg = execute_databricks_sql(sql_code, is_system=False)
            if df is not None and not df.empty:
                updates["raw_results"] = df.to_markdown(index=False)
                # Override LLM's pre-execution placeholder text with the actual data
                updates["final_answer"] = updates["raw_results"]
            else:
                updates["raw_results"] = ""
            updates["execution_error"] = error_msg
        else:
            print("✍️ Writer: Drafted query only. Skipping execution for Human-in-the-Loop.")
            updates["raw_results"] = ""
            updates["execution_error"] = ""
            # Override LLM's description text with the actual SQL code block
            updates["final_answer"] = f"```sql\n{sql_code}\n```"

        updates["correction_plan"] = ""

    return updates


def analyst_node(state: AgentState) -> dict:
    if state.get("active_agent") == "STATUS": return {"final_answer": state.get("final_answer", "") + "🧠 Analyst: Processors standing by! 🟢\n"}

    print("🧠 Analyst: Reviewing data...")
    prompt = f"""
    Chat History: {state.get('chat_history', '')}
    Query: '{state['user_query']}'
    Data: {state.get('raw_results', 'None')}

    Analyze data. Output JSON: {{"target_agent": "Checker", "final_answer": "<your business summary>"}}
    """
    response = _call_gemini_with_retry(prompt=prompt, config_kwargs={"response_mime_type": "application/json", "system_instruction": ANALYST_SYS})
    decision = _safe_json_parse(response.text)

    tokens = response.usage_metadata.total_token_count if response.usage_metadata else 0
    return {
        "target_agent": "Checker",
        "final_answer": decision.get("final_answer", ""),
        "total_tokens": tokens
    }


def checker_node(state: AgentState) -> dict:
    if state.get("active_agent") == "STATUS": return {"final_answer": state.get("final_answer", "") + "🛡️ Checker: QA protocols active! 🟢\n"}

    print("🛡️ Checker: Validating work before consulting Educator...")

    db_error = state.get("execution_error", "")
    if db_error:
        print("⚠️ Checker: Caught Databricks Error! Routing to Educator...")
        return {
            "qa_status": "FAIL",
            "target_agent": "Educator",
            "internal_message": f"DATABRICKS EXECUTION FAILED. Exact Error and Suggestion: {db_error}"
        }

    has_sql = bool(state.get('sql_code'))
    has_data = bool(state.get('raw_results'))
    was_supposed_to_execute = state.get('execute_query', True)

    if has_sql and not has_data and was_supposed_to_execute:
        print("⚠️ Checker: SQL executed but failed or returned empty data! Forcing Educator loop...")
        return {
            "qa_status": "FAIL",
            "target_agent": "Educator",
            "internal_message": "The SQL query was written but execution failed or returned no data."
        }

    prompt = f"""
    Chat History: {state.get('chat_history', 'None')}
    Current Query: {state['user_query']}
    Draft Answer: {state.get('final_answer', 'None')}
    SQL: {state.get('sql_code', 'None')}

    Does this safely and correctly answer the user? Output PASS or FAIL.
    """
    response = _call_gemini_with_retry(prompt=prompt, config_kwargs={"system_instruction": CHECKER_SYS})
    qa_status = "PASS" if "PASS" in response.text.upper() else "FAIL"

    tokens = response.usage_metadata.total_token_count if response.usage_metadata else 0
    if qa_status == "FAIL": print("⚠️ Checker: Issue detected. Alerting Educator.")
    else: print("✅ Checker: Work is solid. Passing to Educator for final sign-off.")

    return {"qa_status": qa_status, "target_agent": "Educator", "total_tokens": tokens}


def educator_node(state: AgentState) -> dict:
    if state.get("active_agent") == "STATUS": return {"final_answer": state.get("final_answer", "") + "🎓 Educator: Learning modules online! 🟢\n", "target_agent": "END"}

    current_loops = state.get("loop_count", 0)

    if state.get("qa_status") == "PASS":
        print("🎓 Educator: QA passed. Finalizing answer for user.")
        # FIX 6: Trim on write
        history = _trim_history(state.get("chat_history", "") + f"\nAI: {state.get('final_answer', '')}")
        return {"target_agent": "END", "chat_history": history}

    print(f"🎓 Educator: Generating correction plan (Attempt {current_loops + 1}/3)...")
    if current_loops >= 3:
        return {"final_answer": "I attempted to resolve this 3 times but failed.", "target_agent": "END", "loop_count": current_loops + 1}

    prompt = f"""
    Chat History: {state.get('chat_history', '')}
    QA Failed. Msg / Databricks Error: {state.get('internal_message', 'Invalid output')}
    Failed SQL: {state.get('sql_code', 'None')}
    Attempt: {current_loops + 1} out of 3

    Read the error and suggestion carefully. Draft a correction plan.
    Output JSON: {{"correction_plan": "...", "new_learning": "...", "target_agent": "SQL_Writer"}}
    """
    response = _call_gemini_with_retry(prompt=prompt, config_kwargs={"response_mime_type": "application/json", "system_instruction": EDUCATOR_SYS})
    decision = _safe_json_parse(response.text)

    if decision.get("new_learning"): append_learning_to_databricks(f"Failed SQL: {state.get('sql_code')}", decision["new_learning"])

    tokens = response.usage_metadata.total_token_count if response.usage_metadata else 0
    return {
        "correction_plan": decision.get("correction_plan", ""),
        "target_agent": decision.get("target_agent", "SQL_Writer"),
        "loop_count": current_loops + 1,
        "total_tokens": tokens
    }

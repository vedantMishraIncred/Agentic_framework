import os
import time
import requests
import urllib3
import pandas as pd
from dotenv import load_dotenv
from google.genai import types

# Silence the security warnings globally (Netskope Bypass)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

IMPORTANT_TABLES = [
    "catalog_2024.kinesis_los.staging_application", "catalog_2024.dms_data.omnifin_beefin_uat_cr_loan_dtl",
]

def execute_databricks_sql(query: str, is_system: bool = False) -> tuple[pd.DataFrame, str]:
    if not is_system:
        padded_query = f" {query.upper().replace('\n', ' ').replace('(', ' ')} "
        forbidden_words = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "CREATE", "REPLACE", "MERGE", "GRANT"]
        is_learnings_query = "AGENT_LEARNINGS" in padded_query
        
        for word in forbidden_words:
            if f" {word} " in padded_query:
                if is_learnings_query and word in ["INSERT", "UPDATE"]:
                    print(f"🧠 Notice: Allowing AI to execute {word} on the agent_learnings table.")
                    continue 
                else:
                    msg = f"SECURITY BLOCK: The AI attempted a '{word}' operation. Execution denied."
                    print(f"🛑 {msg}")
                    return pd.DataFrame(), msg 

    hostname = os.getenv("DATABRICKS_SERVER_HOSTNAME")
    http_path = os.getenv("DATABRICKS_HTTP_PATH")
    token = os.getenv("DATABRICKS_TOKEN")

    if not hostname or not http_path or not token:
        print("⚠️ Missing Databricks credentials in .env")
        return pd.DataFrame(), "Missing Databricks credentials in .env"

    compute_id = http_path.strip('/').split('/')[-1]
    url = f"https://{hostname}/api/2.0/sql/statements/"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {"warehouse_id": compute_id, "statement": query, "wait_timeout": "30s"}

    try:
        response = requests.post(url, headers=headers, json=payload, verify=False)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status", {}).get("state") in ["FAILED", "CANCELED"]:
            error_msg = data.get("status", {}).get("error", {}).get("message", "Unknown error")
            if "agent_learnings" in query.lower() and ("TABLE_OR_VIEW_NOT_FOUND" in error_msg or "not found" in error_msg.lower()):
                return pd.DataFrame(), "" 
            print(f"Databricks SQL Error: {error_msg}")
            return pd.DataFrame(), error_msg

        statement_id = data.get("statement_id")
        while data.get("status", {}).get("state") in ["PENDING", "RUNNING"]:
            time.sleep(2)
            poll_url = f"https://{hostname}/api/2.0/sql/statements/{statement_id}"
            poll_response = requests.get(poll_url, headers=headers, verify=False)
            data = poll_response.json()

        if "manifest" in data and "result" in data and "data_array" in data["result"]:
            columns = [col["name"] for col in data["manifest"]["schema"]["columns"]]
            rows = data["result"]["data_array"]
            return pd.DataFrame(rows, columns=columns), ""
        else:
            return pd.DataFrame(), ""

    except Exception as e:
        msg = f"Databricks REST API Error: {e}"
        print(msg)
        return pd.DataFrame(), msg

def fetch_specific_table_schemas(table_names: list) -> str:
    """🛠️ STEP 1 Tool: Fetches schema explicitly using DESCRIBE EXTENDED.
    Expects fully qualified table names (catalog.schema.table).
    """
    schema_markdown = ""
    for table_name in table_names:
        safe_table = table_name.replace("'", "").replace(";", "").strip()
        query = f"DESCRIBE EXTENDED {safe_table}"
        df, _ = execute_databricks_sql(query, is_system=True)

        if not df.empty:
            schema_markdown += f"\n### Table: {safe_table}\n"
            for _, row in df.iterrows():
                col_name = str(row.get('col_name', '')).strip()

                # Stop reading if we hit Databricks partition/metadata footer
                if not col_name or col_name.startswith('#') or col_name == 'Detailed Table Information':
                    break

                data_type = row.get('data_type', 'unknown')
                comment = row['comment'] if 'comment' in df.columns and pd.notna(row['comment']) and str(row['comment']).strip() != '' else 'No comment'
                schema_markdown += f"- {col_name} ({data_type}) - Desc: {comment}\n"

    return schema_markdown if schema_markdown else "Schema not found for specified table(s)."

def fetch_live_important_schemas() -> str:
    """🛠️ STEP 2 Tool: Fetches columns and comments for IMPORTANT_TABLES."""
    return fetch_specific_table_schemas(IMPORTANT_TABLES)

def list_schemas_in_catalog(catalog: str = "catalog_2024") -> list[str]:
    """Returns all schema/database names within the given catalog."""
    df, _ = execute_databricks_sql(f"SHOW SCHEMAS IN {catalog}", is_system=True)
    if df.empty:
        return []
    # Databricks returns column 'databaseName' or 'namespace' depending on version
    col = "databaseName" if "databaseName" in df.columns else df.columns[0]
    return [str(row[col]) for _, row in df.iterrows()]


def search_catalog_tables(keyword: str, search_type: str = "table", catalog: str = "catalog_2024") -> str:
    """🛠️ STEP 3 Tool: Enumerates all schemas in the catalog, then either matches by table name
    or deep-scans every table for column matches until the char budget is exhausted.

    search_type='table'  — list tables across all schemas, match names against keyword.
    search_type='column' — iterate all schemas/tables and accumulate full schemas until CHAR_LIMIT.
    """
    safe_keyword = keyword.replace("'", "").lower().strip()
    # ~100k chars ≈ 25k tokens — leaves headroom for the Gemini evaluate_schema call
    CHAR_LIMIT = 100_000

    schemas = list_schemas_in_catalog(catalog)
    if not schemas:
        return f"No schemas found in {catalog}."

    print(f"🔎 Finder Step 3: Found {len(schemas)} schema(s) in {catalog}. Starting search...")

    # ── TABLE NAME SEARCH ─────────────────────────────────────────────────────
    if search_type == "table":
        # Build multiple match patterns to handle "hermes notification" → "hermes_notification"
        keyword_underscore = safe_keyword.replace(" ", "_")
        keyword_words = [w for w in safe_keyword.split() if len(w) > 2]  # individual words (skip tiny words)

        def _table_matches(t_name: str) -> bool:
            if safe_keyword in t_name:
                return True
            if keyword_underscore in t_name:
                return True
            # All individual words present in table name
            if keyword_words and all(w in t_name for w in keyword_words):
                return True
            return False

        matched_tables = []
        for schema in schemas:
            fq_schema = f"{catalog}.{schema}"
            df_tables, _ = execute_databricks_sql(f"SHOW TABLES IN {fq_schema}", is_system=True)
            if df_tables.empty:
                continue
            col = "tableName" if "tableName" in df_tables.columns else df_tables.columns[-1]
            for _, row in df_tables.iterrows():
                t_name = str(row.get(col, "")).lower()
                if _table_matches(t_name):
                    matched_tables.append(f"{fq_schema}.{row[col]}")

        if not matched_tables:
            return f"No tables matching '{keyword}' found across all schemas in {catalog}."

        # Cap at 6 matches to keep context healthy
        matched_tables = matched_tables[:6]
        print(f"🔎 Finder Step 3: {len(matched_tables)} matching table(s) found. Fetching schemas...")
        result = f"Table Name Search for '{keyword}' across {catalog} ({len(matched_tables)} match(es)):\n"
        result += fetch_specific_table_schemas(matched_tables)
        return result

    # ── COLUMN NAME SEARCH ────────────────────────────────────────────────────
    else:
        accumulated = ""
        tables_searched = 0
        for schema in schemas:
            if len(accumulated) >= CHAR_LIMIT:
                break
            fq_schema = f"{catalog}.{schema}"
            df_tables, _ = execute_databricks_sql(f"SHOW TABLES IN {fq_schema}", is_system=True)
            if df_tables.empty:
                continue
            col = "tableName" if "tableName" in df_tables.columns else df_tables.columns[-1]
            for _, row in df_tables.iterrows():
                if len(accumulated) >= CHAR_LIMIT:
                    break
                t_name = str(row.get(col, ""))
                fq_table = f"{fq_schema}.{t_name}"
                schema_text = fetch_specific_table_schemas([fq_table])
                if "Schema not found" not in schema_text:
                    accumulated += schema_text
                    tables_searched += 1

        if not accumulated:
            return f"No table schemas found in {catalog}."

        print(f"🔎 Finder Step 3: Column scan complete — {tables_searched} table(s) scanned, {len(accumulated)} chars accumulated.")
        return f"Column Search — Full Catalog Scan ({tables_searched} tables from {catalog}):\n{accumulated}"

def fetch_knowledge_from_databricks(kb_type: str) -> str:
    if kb_type == "schema":
        return fetch_live_important_schemas()
    elif kb_type == "learnings":
        query = "SELECT anomaly_description, resolution FROM catalog_2024.kinesis_los.agent_learnings LIMIT 20"
        df, _ = execute_databricks_sql(query, is_system=True)
        if not df.empty: return df.to_markdown(index=False)
        return "No previous learnings found."
    return ""

def append_learning_to_databricks(anomaly: str, resolution: str):
    safe_anomaly = anomaly.replace("'", "''")
    safe_resolution = resolution.replace("'", "''")
    query = f"""
    INSERT INTO catalog_2024.kinesis_los.agent_learnings (anomaly_description, resolution, logged_at)
    VALUES ('{safe_anomaly}', '{safe_resolution}', CURRENT_TIMESTAMP())
    """
    execute_databricks_sql(query, is_system=True)

def get_google_search_tool():
    return types.Tool(google_search=types.GoogleSearch())
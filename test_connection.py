import os
# --- THE NETSKOPE FIX ---
# This MUST be the very first import before anything else!
import pip_system_certs.wrapt_requests
# ------------------------

from databricks import sql
from dotenv import load_dotenv

# Load your .env file
load_dotenv()

hostname = os.getenv("DATABRICKS_SERVER_HOSTNAME")
http_path = os.getenv("DATABRICKS_HTTP_PATH")
token = os.getenv("DATABRICKS_TOKEN")

print(f"🚀 Attempting to connect through Netskope Gateway (MAA2) to: {hostname}...")

try:
    # We can usually remove the bypass hacks now because Python naturally trusts Netskope!
    connection = sql.connect(
        server_hostname=hostname,
        http_path=http_path,
        access_token=token
    )
    
    cursor = connection.cursor()
    print("✅ Connection established! Running test query...")
    
    cursor.execute("SELECT 1 AS Connection_Test")
    result = cursor.fetchall()
    
    print(f"🎉 SUCCESS! Python has successfully navigated Netskope. Result: {result}")
    
    cursor.close()
    connection.close()

except Exception as e:
    print(f"❌ CONNECTION FAILED. Error details:\n{e}")
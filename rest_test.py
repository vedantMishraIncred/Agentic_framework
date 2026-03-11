import os
import requests
import urllib3
from dotenv import load_dotenv

# Silence the security warnings for the test
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

hostname = os.getenv("DATABRICKS_SERVER_HOSTNAME")
token = os.getenv("DATABRICKS_TOKEN")

print(f"🔍 Testing standard HTTPS web connection to: {hostname}...")

try:
    # We are asking Databricks just to list your clusters. No SQL, no Thrift.
    url = f"https://{hostname}/api/2.0/clusters/list"
    headers = {"Authorization": f"Bearer {token}"}
    
    # verify=False forces standard Python to ignore Netskope's fake certificate
    response = requests.get(url, headers=headers, verify=False, timeout=15)
    
    print(f"📡 Server Status Code: {response.status_code}")
    
    if response.status_code == 200:
        print("✅ SUCCESS! The network allows Python through. The Databricks SQL Connector is the problem.")
    elif response.status_code in [401, 403]:
        print("⚠️ REACHED SERVER, BUT DENIED. Check if your Databricks Token is expired or invalid.")
    else:
        print(f"❌ REACHED SERVER, BUT FAILED: {response.text}")
        
except Exception as e:
    print(f"🛑 CRITICAL NETWORK BLOCK: Netskope is aggressively killing the connection.\nError: {e}")
import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

# Trying direct connection instead of pooler
conn_str = os.getenv("SUPABASE_CONNECTION_STRING")
print(f"Testing connection string: {conn_str}")

try:
    conn = psycopg2.connect(conn_str)
    print("✅ Successfully connected!")
    conn.close()
except Exception as e:
    print(f"❌ Connection failed: {e}")

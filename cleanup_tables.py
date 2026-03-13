"""
Run this once to drop old vector store tables from Supabase
so we can start fresh with the correct 3072-dim schema.
"""
import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()
conn_str = os.environ.get("SUPABASE_CONNECTION_STRING")

try:
    conn = psycopg2.connect(conn_str)
    conn.autocommit = True
    cur = conn.cursor()

    # Drop any old founder resource collections
    for table in ["founder_resources", "founder_resources_v2", "founder_resources_v3"]:
        cur.execute(f'DROP TABLE IF EXISTS vecs."{table}" CASCADE;')
        print(f"✅ Dropped table vecs.{table} (if it existed)")

    cur.close()
    conn.close()
    print("\nDone! You can now run app.py fresh.")
except Exception as e:
    print(f"❌ Error: {e}")

import os
import json
import time
import logging
from dotenv import load_dotenv
from typing import List, Optional

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.llms.nvidia import NVIDIA
from llama_index.embeddings.nvidia import NVIDIAEmbedding
from llama_index.vector_stores.supabase import SupabaseVectorStore
from pydantic import BaseModel, Field

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

load_dotenv()

# ─── Configuration ──────────────────────────────────────────────────────────
# Using NVIDIA NIM for the LLM
llm = NVIDIA(
    model="openai/gpt-oss-20b",
    api_key=os.environ.get("GOOGLE_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1",
    max_tokens=4096,
    context_window=32768,
    temperature=1.0
)

# Using NVIDIA NIM for Embeddings
embed_model = NVIDIAEmbedding(
    model="nvidia/nv-embedqa-e5-v5",
    api_key=os.environ.get("GOOGLE_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1"
)

Settings.llm = llm
Settings.embed_model = embed_model

def get_vector_store() -> SupabaseVectorStore:
    conn_str = os.environ.get("SUPABASE_CONNECTION_STRING")
    return SupabaseVectorStore(
        postgres_connection_string=conn_str,
        collection_name="founder_resources_v5", # Match the NVIDIA collection
        dimension=1024
    )

def query_rag(user_query: str):
    vector_store = get_vector_store()
    index = VectorStoreIndex.from_vector_store(vector_store)
    query_engine = index.as_query_engine(
        response_mode="compact" # Reliable for smaller models
    )
    return query_engine.query(user_query)

if __name__ == "__main__":
    print("🚀 NVIDIA-Powered Founder Resource RAG")
    print("Type your questions below. Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("🔍 Ask your question: ").strip()
        
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye! 👋")
            break
            
        if not user_input:
            continue

        try:
            print("\n⏳ Processing with NVIDIA...")
            response = query_rag(user_input)
            print("\n📄 NVIDIA Response:")
            print(response.response)
            print("\n" + "─" * 50 + "\n")
        except Exception as e:
            print(f"\n⚠️  Error: {e}\n")

import os
import json
import time
import logging
from dotenv import load_dotenv
from typing import List, Optional

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.core.node_parser import TokenTextSplitter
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
# NVIDIA NIM has a strict 512 token limit. We use a very conservative chunk size.
chunk_size = 256
Settings.node_parser = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=20)

def get_vector_store() -> SupabaseVectorStore:
    conn_str = os.environ.get("SUPABASE_CONNECTION_STRING")
    return SupabaseVectorStore(
        postgres_connection_string=conn_str,
        collection_name="founder_resources_v5",
        dimension=1024
    )

# ─── Ingestion Step ──────────────────────────────────────────────────────────
def ingest_documents(data_dir: str = "data"):
    print("📂 Loading and parsing documents...")
    documents = SimpleDirectoryReader(data_dir).load_data()
    nodes = Settings.node_parser.get_nodes_from_documents(documents)
    print(f"   Generated {len(nodes)} document nodes.")

    vector_store = get_vector_store()
    
    # We'll batch the embeddings manually to handle rate limits and errors
    batch_size = 5
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i:i + batch_size]
        print(f"⏳ Embedding batch {i//batch_size + 1}/{(len(nodes)//batch_size)+1}...")
        
        try:
            # Manually trigger embeddings for the batch
            for node in batch:
                node.embedding = embed_model.get_text_embedding(node.get_content())
                time.sleep(0.2) # small delay
            
            # Add to vector store
            vector_store.add(batch)
            print(f"✅ Batch saved.")
        except Exception as e:
            print(f"⚠️ Error at batch {i}: {e}")
            if "exceeds maximum allowed token size" in str(e):
                print("   Skipping this large node and continuing...")
                continue
            break
        
    print("\n✅ Ingestion finished.")

def query_rag(user_query: str):
    vector_store = get_vector_store()
    index = VectorStoreIndex.from_vector_store(vector_store)
    query_engine = index.as_query_engine(response_mode="compact")
    return query_engine.query(user_query)

if __name__ == "__main__":
    # To re-ingest, uncomment this:
    ingest_documents()
    
    test_query = "I am a first-gen Latina founder in Hayward, what grants exist for me?"
    print(f"\n🔍 Query: {test_query}\n")
    response = query_rag(test_query)
    print("📄 NVIDIA Response:")
    print(response.response)

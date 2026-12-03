import os
import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path
from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"   # must match the embedding pipeline


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories
    # TODO: Create list of directories that match specific criteria (directory type and name pattern)
    chroma_dirs = [d for d in current_dir.iterdir()
                   if d.is_dir() and "chroma" in d.name.lower()]

    # TODO: Loop through each discovered directory
    for chroma_dir in chroma_dirs:
        # TODO: Wrap connection attempt in try-except block for error handling
        try:
            # TODO: Initialize database client with directory path and configuration settings
            client = chromadb.PersistentClient(path=str(chroma_dir),
                                               settings=Settings(anonymized_telemetry=False))
            
            # TODO: Retrieve list of available collections from the database
            collections = client.list_collections()
            
            # TODO: Loop through each collection found
            for collection in collections:
                # TODO: Create unique identifier key combining directory and collection names
                key = f"{chroma_dir.name}::{collection.name}"

                # TODO: Get document count with fallback for unsupported operations
                try:
                    count = client.get_collection(collection.name).count()
                except Exception:
                    count = "unknown"

                # TODO: Build information dictionary containing:
                info = {
                    # TODO: Store directory path as string
                    "directory": str(chroma_dir),
                    # TODO: Store collection name
                    "collection_name": collection.name,
                    # TODO: Create user-friendly display name
                    "display_name": f"{collection.name} ({chroma_dir.name}, {count} chunks)",
                    "document_count": str(count),
                }
                # TODO: Add collection information to backends dictionary
                backends[key] = info
        
        # TODO: Handle connection or access errors gracefully
        except Exception as e:
            # TODO: Create fallback entry for inaccessible directories
            # TODO: Include error information in display name with truncation
            # TODO: Set appropriate fallback values for missing information
            backends[f"{chroma_dir.name}::error"] = {
                "directory": str(chroma_dir),
                "collection_name": "",
                "display_name": f"{chroma_dir.name} (error: {str(e)[:50]}...)",
                "document_count": "0",
            }

    # TODO: Return complete backends dictionary with all discovered collections
    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    try:
        # TODO: Create a chomadb persistentclient
        client = chromadb.PersistentClient(path=chroma_dir,
                                           settings=Settings(anonymized_telemetry=False))
        # TODO: Return the collection with the collection_name
        collection = client.get_collection(name=collection_name)
        return collection, True, None          # chat.py expects (collection, success, error)
    except Exception as e:
        return None, False, str(e)


def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    # TODO: Initialize filter variable to None (represents no filtering)
    where_filter = None

    # TODO: Check if filter parameter exists and is not set to "all" or equivalent
    # TODO: If filter conditions are met, create filter dictionary with appropriate field-value pairs
    if mission_filter and mission_filter.lower() not in ("all", "all missions", "none", ""):
        where_filter = {"mission": mission_filter}       # e.g. "apollo_13"

    # Embed the question with the same OpenAI model used for the chunks.
    # chat.py stores the sidebar key in CHROMA_OPENAI_API_KEY.
    api_key = os.getenv("CHROMA_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    openai_client = OpenAI(api_key=api_key)
    query_embedding = openai_client.embeddings.create(
        model=EMBEDDING_MODEL, input=[query]
    ).data[0].embedding

    # TODO: Execute database query with the following parameters:
    results = collection.query(
        # TODO: Pass search query in the required format
        query_embeddings=[query_embedding],
        # TODO: Set maximum number of results to return
        n_results=n_results,
        # TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    # TODO: Return query results to caller
    return results          # already sorted by similarity (closest first)


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""
    
    # TODO: Initialize list with header text for context section
    context_parts = ["### Retrieved context from NASA mission archives"]
    seen = set()    # to skip repeated snippets

    # TODO: Loop through paired documents and their metadata using enumeration
    for i, (doc, metadata) in enumerate(zip(documents, metadatas), start=1):
        if doc in seen:
            continue
        seen.add(doc)

        # TODO: Extract mission information from metadata with fallback value
        mission = metadata.get("mission", "unknown")
        # TODO: Clean up mission name formatting (replace underscores, capitalize)
        mission = mission.replace("_", " ").title()             # "apollo_13" -> "Apollo 13"
        # TODO: Extract source information from metadata with fallback value  
        source = metadata.get("source", "unknown source")
        # TODO: Extract category information from metadata with fallback value
        category = metadata.get("document_category", "general")
        # TODO: Clean up category name formatting (replace underscores, capitalize)
        category = category.replace("_", " ").title()
        
        # TODO: Create formatted source header with index number and extracted information
        header = f"\n[Source {i}] Mission: {mission} | Document: {source} | Category: {category}"
        # TODO: Add source header to context parts list
        context_parts.append("-" * 80 + header + "\n" + "-" * 80)
        
        # TODO: Check document length and truncate if necessary
        if len(doc) > 2000:
            doc = doc[:2000] + " [...truncated]"
        # TODO: Add truncated or full document content to context parts list
        context_parts.append(doc)

    # TODO: Join all context parts with newlines and return formatted string
    return "\n".join(context_parts)
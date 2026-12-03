#!/usr/bin/env python3
"""
ChromaDB Embedding Pipeline for NASA Space Mission Data - Text Files Only

This script reads parsed text data from various NASA space mission folders and creates
a permanent ChromaDB collection with OpenAI embeddings for RAG applications.
Optimized to process only text files to avoid duplication with JSON versions.

Supported data sources:
- Apollo 11 extracted data (text files only)
- Apollo 13 extracted data (text files only)
- Apollo 11 Textract extracted data (text files only)
- Challenger transcribed audio data (text files only)
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
import openai
from openai import OpenAI
import hashlib
import time
from datetime import datetime
import argparse
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chroma_embedding_text_only.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ChromaEmbeddingPipelineTextOnly:
    """Pipeline for creating ChromaDB collections with OpenAI embeddings - Text files only"""
    
    def __init__(self, 
                 openai_api_key: str,
                 chroma_persist_directory: str = "./chroma_db",
                 collection_name: str = "nasa_space_missions_text",
                 embedding_model: str = "text-embedding-3-small",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        """
        Initialize the embedding pipeline
        
        Args:
            openai_api_key: OpenAI API key
            chroma_persist_directory: Directory to persist ChromaDB
            collection_name: Name of the ChromaDB collection
            embedding_model: OpenAI embedding model to use
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive number of characters")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=openai_api_key)

        # Store configuration parameters
        self.chroma_persist_directory = chroma_persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize ChromaDB client (persistent, on disk)
        Path(chroma_persist_directory).mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=chroma_persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # Create or get collection. The OpenAI embedding function is recorded in
        # the collection config (key read from CHROMA_OPENAI_API_KEY, never stored),
        # and the model name is kept in metadata so the RAG client embeds queries
        # with the same model. Cosine distance suits OpenAI embeddings.
        os.environ.setdefault("CHROMA_OPENAI_API_KEY", openai_api_key)
        embedding_function = OpenAIEmbeddingFunction(
            api_key_env_var="CHROMA_OPENAI_API_KEY",
            model_name=embedding_model
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={
                "description": "NASA Apollo 11, Apollo 13 and Challenger mission documents",
                "embedding_model": embedding_model,
            }
        )
        logger.info(f"Using collection '{collection_name}' in {chroma_persist_directory} "
                    f"({self.collection.count()} existing chunks)")

    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Text to chunk
            metadata: Base metadata for the text
            
        Returns:
            List of (chunk_text, chunk_metadata) tuples
        """
        if not text or not text.strip():
            return []

        # (start, end) character spans into the original text
        spans: List[Tuple[int, int]] = []

        # Handle short texts that don't need chunking
        if len(text) <= self.chunk_size:
            spans.append((0, len(text)))
        else:
            # Chunking with overlap: each chunk is at most chunk_size characters,
            # and every chunk starts exactly chunk_overlap characters before the
            # previous chunk ended.
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))

                # Try to break at a sentence boundary (or failing that a line
                # break / space) in the second half of the window, so chunks end
                # on natural boundaries without becoming too small.
                if end < len(text):
                    end = self._find_break_point(text, start, end)

                spans.append((start, end))
                if end >= len(text):
                    break

                next_start = end - self.chunk_overlap
                # Guarantee forward progress even with unusual settings
                start = next_start if next_start > start else end

        # Create metadata for each chunk
        chunks = []
        kept_spans = [(s, e) for s, e in spans if text[s:e].strip()]
        for index, (start, end) in enumerate(kept_spans):
            chunk_metadata = dict(metadata)
            chunk_metadata.update({
                'chunk_index': index,
                'total_chunks': len(kept_spans),
                'chunk_start': start,
                'chunk_end': end,
                'chunk_length': end - start,
                'chunk_size_setting': self.chunk_size,
                'chunk_overlap_setting': self.chunk_overlap,
            })
            chunks.append((text[start:end], chunk_metadata))
        return chunks

    def _find_break_point(self, text: str, start: int, end: int) -> int:
        """
        Find a good place to end a chunk inside text[start:end].

        Looks (from the end backwards) for a sentence end, then a line break,
        then a space, but only in the second half of the window. Returns an
        index <= end, so a chunk can never exceed chunk_size.
        """
        min_end = start + max(self.chunk_overlap + 1, self.chunk_size // 2)
        window = text[min_end:end]

        for separators in (('. ', '! ', '? ', '.\n', '!\n', '?\n'), ('\n',), (' ',)):
            best = max(window.rfind(sep) for sep in separators)
            if best != -1:
                # Keep the punctuation/newline in this chunk
                return min_end + best + 1
        return end
    
    def check_document_exists(self, doc_id: str) -> bool:
        """
        Check if a document with the given ID already exists in the collection
        
        Args:
            doc_id: Document ID to check
            
        Returns:
            True if document exists, False otherwise
        """
        try:
            result = self.collection.get(ids=[doc_id], include=[])
            return len(result.get('ids', [])) > 0
        except Exception as e:
            logger.error(f"Error checking document {doc_id}: {e}")
            return False

    def get_existing_ids(self, doc_ids: List[str]) -> set:
        """Return the subset of doc_ids already in the collection (one call per batch)."""
        if not doc_ids:
            return set()
        try:
            result = self.collection.get(ids=doc_ids, include=[])
            return set(result.get('ids', []))
        except Exception as e:
            logger.error(f"Error checking existing documents: {e}")
            return set()
    
    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        """
        Update an existing document in the collection
        
        Args:
            doc_id: Document ID to update
            text: New text content
            metadata: New metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get new embedding
            embedding = self.get_embedding(text)
            
            # Update the document
            self.collection.update(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata],
                embeddings=[embedding]
            )
            logger.debug(f"Updated document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            return False
    
    def delete_documents_by_source(self, source_pattern: str) -> int:
        """
        Delete all documents from a specific source (useful for re-processing files)
        
        Args:
            source_pattern: Pattern to match source names
            
        Returns:
            Number of documents deleted
        """
        try:
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents matching the source pattern
            ids_to_delete = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if source_pattern in metadata.get('source', ''):
                    ids_to_delete.append(all_docs['ids'][i])
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} documents matching source pattern: {source_pattern}")
                return len(ids_to_delete)
            else:
                logger.info(f"No documents found matching source pattern: {source_pattern}")
                return 0
                
        except Exception as e:
            logger.error(f"Error deleting documents by source: {e}")
            return 0
    
    def get_file_documents(self, file_path: Path) -> List[str]:
        """
        Get all document IDs for a specific file
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of document IDs for the file
        """
        try:
            source = file_path.stem
            mission = self.extract_mission_from_path(file_path)
            
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents from this file
            file_doc_ids = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if (metadata.get('source') == source and 
                    metadata.get('mission') == mission):
                    file_doc_ids.append(all_docs['ids'][i])
            
            return file_doc_ids
            
        except Exception as e:
            logger.error(f"Error getting file documents: {e}")
            return []
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get OpenAI embedding for text
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        return self.get_embeddings([text])[0]

    def get_embeddings(self, texts: List[str], max_retries: int = 3) -> List[List[float]]:
        """
        Get OpenAI embeddings for several texts in one API call (much faster
        than one call per chunk), retrying on temporary errors.

        Args:
            texts: Texts to embed

        Returns:
            One embedding vector per text, in the same order
        """
        if not texts:
            return []
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                response = self.openai_client.embeddings.create(
                    model=self.embedding_model,
                    input=texts
                )
                # The API returns items with an index; sort to be safe
                data = sorted(response.data, key=lambda item: item.index)
                return [item.embedding for item in data]
            except (openai.RateLimitError, openai.APIConnectionError,
                    openai.APITimeoutError, openai.InternalServerError) as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(f"Embedding request failed ({e.__class__.__name__}), "
                               f"retry {attempt}/{max_retries} in {wait}s")
                time.sleep(wait)
            except Exception as e:
                logger.error(f"Error creating embeddings: {e}")
                raise
        raise RuntimeError(f"Embedding request failed after {max_retries} attempts: {last_error}")

    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """
        Generate stable document ID based on file path and chunk position
        This allows for document updates without changing IDs
        """
        # Format: mission_source_chunk_0001
        mission = metadata.get('mission') or self.extract_mission_from_path(file_path)
        source = metadata.get('source') or file_path.stem
        chunk_index = int(metadata.get('chunk_index', 0))
        return f"{mission}_{source}_chunk_{chunk_index:04d}"
    
    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Process plain text files with enhanced metadata extraction
        
        Args:
            file_path: Path to text file
            
        Returns:
            List of (text, metadata) tuples
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if not content.strip():
                return []
            
            # Enhanced metadata extraction
            metadata = {
                'source': file_path.stem,
                'file_path': str(file_path),
                'file_type': 'text',
                'content_type': 'full_text',
                'mission': self.extract_mission_from_path(file_path),
                'data_type': self.extract_data_type_from_path(file_path),
                'document_category': self.extract_document_category_from_filename(file_path.name),
                'file_size': len(content),
                'processed_timestamp': datetime.now().isoformat()
            }
            
            return self.chunk_text(content, metadata)
            
        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}")
            return []
    
    def extract_mission_from_path(self, file_path: Path) -> str:
        """Extract mission name from file path"""
        path_str = str(file_path).lower()
        if 'apollo11' in path_str or 'apollo_11' in path_str:
            return 'apollo_11'
        elif 'apollo13' in path_str or 'apollo_13' in path_str:
            return 'apollo_13'
        elif 'challenger' in path_str:
            return 'challenger'
        else:
            return 'unknown'
    
    def extract_data_type_from_path(self, file_path: Path) -> str:
        """Extract data type from file path"""
        path_str = str(file_path).lower()
        if 'transcript' in path_str:
            return 'transcript'
        elif 'textract' in path_str:
            return 'textract_extracted'
        elif 'audio' in path_str:
            return 'audio_transcript'
        elif 'flight_plan' in path_str:
            return 'flight_plan'
        else:
            return 'document'
    
    def extract_document_category_from_filename(self, filename: str) -> str:
        """Extract document category from filename for better organization"""
        filename_lower = filename.lower()
        
        # Apollo transcript types
        if 'pao' in filename_lower:
            return 'public_affairs_officer'
        elif 'cm' in filename_lower:
            return 'command_module'
        elif 'tec' in filename_lower:
            return 'technical'
        elif 'flight_plan' in filename_lower:
            return 'flight_plan'
        
        # Challenger audio segments
        elif 'mission_audio' in filename_lower:
            return 'mission_audio'
        
        # NASA archive documents
        elif 'ntrs' in filename_lower:
            return 'nasa_archive'
        elif '19900066485' in filename_lower:
            return 'technical_report'
        elif '19710015566' in filename_lower:
            return 'mission_report'
        
        # General categories
        elif 'full_text' in filename_lower:
            return 'complete_document'
        else:
            return 'general_document'
    
    def scan_text_files_only(self, base_path: str) -> List[Path]:
        """
        Scan data directories for text files only (avoiding JSON duplicates)
        
        Args:
            base_path: Base directory path
            
        Returns:
            List of text file paths to process
        """
        base_path = Path(base_path)
        files_to_process = []
        
        # Define directories to scan
        data_dirs = [
            'apollo11',
            'apollo13',
            'challenger'
        ]
        
        for data_dir in data_dirs:
            dir_path = base_path / data_dir
            if dir_path.exists():
                logger.info(f"Scanning directory: {dir_path}")
                
                # Find only text files
                text_files = list(dir_path.glob('**/*.txt'))
                files_to_process.extend(text_files)
                logger.info(f"Found {len(text_files)} text files in {data_dir}")
        
        # Filter out unwanted files
        filtered_files = []
        for file_path in files_to_process:
            # Skip system files and summaries
            if (file_path.name.startswith('.') or 
                'summary' in file_path.name.lower() or
                file_path.suffix.lower() != '.txt'):
                continue
            filtered_files.append(file_path)
        
        logger.info(f"Total text files to process: {len(filtered_files)}")
        
        # Log file breakdown by mission
        mission_counts = {}
        for file_path in filtered_files:
            mission = self.extract_mission_from_path(file_path)
            mission_counts[mission] = mission_counts.get(mission, 0) + 1
        
        logger.info("Files by mission:")
        for mission, count in mission_counts.items():
            logger.info(f"  {mission}: {count} files")
        
        return filtered_files
    
    def add_documents_to_collection(self, documents: List[Tuple[str, Dict[str, Any]]], 
                                   file_path: Path, batch_size: int = 50, 
                                   update_mode: str = 'skip') -> Dict[str, int]:
        """
        Add documents to ChromaDB collection in batches with update handling
        
        Args:
            documents: List of (text, metadata) tuples
            file_path: Path to the source file
            batch_size: Number of documents to process in each batch
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Dictionary with counts of added, updated, and skipped documents
        """
        if not documents:
            return {'added': 0, 'updated': 0, 'skipped': 0}
        
        stats = {'added': 0, 'updated': 0, 'skipped': 0}
        
        if update_mode not in ('skip', 'update', 'replace'):
            raise ValueError(f"Unknown update_mode: {update_mode}")

        # 'replace': remove every existing chunk from this file, then add fresh
        if update_mode == 'replace':
            existing_file_ids = self.get_file_documents(file_path)
            if existing_file_ids:
                for i in range(0, len(existing_file_ids), 1000):
                    self.collection.delete(ids=existing_file_ids[i:i + 1000])
                logger.info(f"Replace mode: deleted {len(existing_file_ids)} old chunks from {file_path.name}")

        # Process documents in batches
        for batch_start in range(0, len(documents), batch_size):
            batch = documents[batch_start:batch_start + batch_size]
            ids = [self.generate_document_id(file_path, meta) for _, meta in batch]
            existing = set() if update_mode == 'replace' else self.get_existing_ids(ids)

            to_add, to_update = [], []
            for doc_id, (text, meta) in zip(ids, batch):
                if doc_id in existing:
                    if update_mode == 'skip':
                        stats['skipped'] += 1
                    else:  # 'update'
                        to_update.append((doc_id, text, meta))
                else:
                    to_add.append((doc_id, text, meta))

            # Embed only the chunks we are going to write
            work = to_add + to_update
            if not work:
                continue
            embeddings = self.get_embeddings([text for _, text, _ in work])
            add_embeddings = embeddings[:len(to_add)]
            update_embeddings = embeddings[len(to_add):]

            if to_add:
                self.collection.add(
                    ids=[d for d, _, _ in to_add],
                    documents=[t for _, t, _ in to_add],
                    metadatas=[m for _, _, m in to_add],
                    embeddings=add_embeddings
                )
                stats['added'] += len(to_add)

            if to_update:
                self.collection.update(
                    ids=[d for d, _, _ in to_update],
                    documents=[t for _, t, _ in to_update],
                    metadatas=[m for _, _, m in to_update],
                    embeddings=update_embeddings
                )
                stats['updated'] += len(to_update)

            logger.debug(f"{file_path.name}: batch {batch_start // batch_size + 1} "
                         f"(+{len(to_add)} added, ~{len(to_update)} updated)")

        return stats
    
    def process_all_text_data(self, base_path: str, update_mode: str = 'skip') -> Dict[str, int]:
        """
        Process all text files and add to ChromaDB
        
        Args:
            base_path: Base directory containing data folders
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents (default)
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Statistics about processed files
        """
        stats = {
            'files_processed': 0,
            'documents_added': 0,
            'documents_updated': 0,
            'documents_skipped': 0,
            'errors': 0,
            'total_chunks': 0,
            'missions': {}
        }
        
        # Get files to process
        files = self.scan_text_files_only(base_path)
        if not files:
            logger.warning(f"No text files found under {base_path} "
                           f"(expected apollo11/, apollo13/, challenger/ folders)")
            return stats

        for file_number, file_path in enumerate(files, start=1):
            mission = self.extract_mission_from_path(file_path)
            mission_stats = stats['missions'].setdefault(
                mission, {'files': 0, 'chunks': 0, 'added': 0, 'updated': 0, 'skipped': 0})
            try:
                logger.info(f"[{file_number}/{len(files)}] Processing {file_path.name}")
                documents = self.process_text_file(file_path)
                if not documents:
                    logger.warning(f"No content in {file_path.name}, skipping")
                    continue

                result = self.add_documents_to_collection(
                    documents, file_path, batch_size=self.batch_size, update_mode=update_mode)

                stats['files_processed'] += 1
                stats['total_chunks'] += len(documents)
                stats['documents_added'] += result['added']
                stats['documents_updated'] += result['updated']
                stats['documents_skipped'] += result['skipped']
                mission_stats['files'] += 1
                mission_stats['chunks'] += len(documents)
                mission_stats['added'] += result['added']
                mission_stats['updated'] += result['updated']
                mission_stats['skipped'] += result['skipped']
                logger.info(f"    {len(documents)} chunks: +{result['added']} added, "
                            f"~{result['updated']} updated, ={result['skipped']} skipped")
            except Exception as e:
                # One bad file should not stop the whole run
                stats['errors'] += 1
                logger.error(f"Error processing {file_path}: {e}")

        return stats

    @property
    def batch_size(self) -> int:
        return getattr(self, '_batch_size', 50)

    @batch_size.setter
    def batch_size(self, value: int):
        self._batch_size = max(1, int(value))

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the ChromaDB collection"""
        try:
            return {
                'collection_name': self.collection.name,
                'document_count': self.collection.count(),
                'metadata': self.collection.metadata,
                'persist_directory': self.chroma_persist_directory,
                'embedding_model': self.embedding_model,
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {'collection_name': self.collection_name, 'error': str(e)}
    
    def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Query the collection for testing
        
        Args:
            query_text: Query text
            n_results: Number of results to return
            
        Returns:
            Query results
        """
        try:
            query_embedding = self.get_embedding(query_text)
            return self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )
        except Exception as e:
            logger.error(f"Error querying collection: {e}")
            return {}
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get detailed statistics about the collection"""
        try:
            # Get all documents to analyze
            all_docs = self.collection.get()
            
            if not all_docs['metadatas']:
                return {'error': 'No documents in collection'}
            
            stats = {
                'total_documents': len(all_docs['metadatas']),
                'missions': {},
                'data_types': {},
                'document_categories': {},
                'file_types': {}
            }
            
            # Analyze metadata
            for metadata in all_docs['metadatas']:
                mission = metadata.get('mission', 'unknown')
                data_type = metadata.get('data_type', 'unknown')
                doc_category = metadata.get('document_category', 'unknown')
                file_type = metadata.get('file_type', 'unknown')
                
                # Count by mission
                stats['missions'][mission] = stats['missions'].get(mission, 0) + 1
                
                # Count by data type
                stats['data_types'][data_type] = stats['data_types'].get(data_type, 0) + 1
                
                # Count by document category
                stats['document_categories'][doc_category] = stats['document_categories'].get(doc_category, 0) + 1
                
                # Count by file type
                stats['file_types'][file_type] = stats['file_types'].get(file_type, 0) + 1

            # Number of distinct source files and average chunk length
            stats['unique_source_files'] = len({
                (m.get('mission'), m.get('source')) for m in all_docs['metadatas']})
            lengths = [m.get('chunk_length') for m in all_docs['metadatas']
                       if isinstance(m.get('chunk_length'), int)]
            if lengths:
                stats['avg_chunk_length_chars'] = round(sum(lengths) / len(lengths), 1)
                stats['max_chunk_length_chars'] = max(lengths)

            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='ChromaDB Embedding Pipeline for NASA Data')
    parser.add_argument('--data-path', default='./data_text',
                        help='Folder containing apollo11/, apollo13/ and challenger/ (default: ./data_text)')
    parser.add_argument('--openai-key', default=os.getenv('OPENAI_API_KEY'),
                        help='OpenAI API key (defaults to the OPENAI_API_KEY environment variable)')
    parser.add_argument('--chroma-dir', default='./chroma_db_openai', help='ChromaDB persist directory')
    parser.add_argument('--collection-name', default='nasa_space_missions_text', help='Collection name')
    parser.add_argument('--embedding-model', default='text-embedding-3-small', help='OpenAI embedding model')
    parser.add_argument('--chunk-size', type=int, default=500, help='Text chunk size')
    parser.add_argument('--chunk-overlap', type=int, default=100, help='Chunk overlap size')
    parser.add_argument('--batch-size', type=int, default=50, help='Batch size for processing')
    parser.add_argument('--update-mode', choices=['skip', 'update', 'replace'], default='skip',
                       help='How to handle existing documents: skip, update, or replace')
    parser.add_argument('--test-query', help='Test query after processing')
    parser.add_argument('--stats-only', action='store_true', help='Only show collection statistics')
    parser.add_argument('--delete-source', help='Delete all documents from a specific source pattern')
    
    args = parser.parse_args()

    if not args.openai_key:
        parser.error("No OpenAI API key: pass --openai-key or set OPENAI_API_KEY")
    if args.chunk_overlap >= args.chunk_size:
        parser.error("--chunk-overlap must be smaller than --chunk-size")

    # Initialize pipeline
    logger.info("Initializing ChromaDB Embedding Pipeline...")
    logger.info(f"Settings: chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap}, "
                f"batch_size={args.batch_size}, model={args.embedding_model}, "
                f"chroma_dir={args.chroma_dir}, collection={args.collection_name}")
    pipeline = ChromaEmbeddingPipelineTextOnly(
        openai_api_key=args.openai_key,
        chroma_persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    pipeline.batch_size = args.batch_size
    
    # Handle delete source operation
    if args.delete_source:
        deleted_count = pipeline.delete_documents_by_source(args.delete_source)
        logger.info(f"Deleted {deleted_count} documents matching source pattern: {args.delete_source}")
        return
    
    # If stats only, show collection statistics and exit
    if args.stats_only:
        logger.info("Collection Statistics:")
        info = pipeline.get_collection_info()
        logger.info(f"collection_name: {info.get('collection_name')}")
        logger.info(f"persist_directory: {info.get('persist_directory')}")
        logger.info(f"collection_size (chunks): {info.get('document_count')}")
        stats = pipeline.get_collection_stats()
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        return
    
    # Process all data
    logger.info(f"Starting text data processing with update mode: {args.update_mode}")
    start_time = time.time()
    
    stats = pipeline.process_all_text_data(args.data_path, update_mode=args.update_mode)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Print results
    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Files processed: {stats['files_processed']}")
    logger.info(f"Total chunks created: {stats['total_chunks']}")
    logger.info(f"Documents added to collection: {stats['documents_added']}")
    logger.info(f"Documents updated in collection: {stats['documents_updated']}")
    logger.info(f"Documents skipped (already exist): {stats['documents_skipped']}")
    logger.info(f"Errors: {stats['errors']}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")
    
    # Mission breakdown
    logger.info("\nMission breakdown:")
    for mission, mission_stats in stats['missions'].items():
        logger.info(f"  {mission}: {mission_stats['files']} files, {mission_stats['chunks']} chunks")
        logger.info(f"    Added: {mission_stats['added']}, Updated: {mission_stats['updated']}, Skipped: {mission_stats['skipped']}")
    
    # Collection info
    collection_info = pipeline.get_collection_info()
    logger.info(f"\nCollection: {collection_info.get('collection_name', 'N/A')}")
    logger.info(f"Total documents in collection: {collection_info.get('document_count', 'N/A')}")
    
    # Test query if provided
    if args.test_query:
        logger.info(f"\nTesting query: '{args.test_query}'")
        results = pipeline.query_collection(args.test_query)
        if results and 'documents' in results:
            logger.info(f"Found {len(results['documents'][0])} results:")
            for i, doc in enumerate(results['documents'][0][:3]):  # Show top 3
                logger.info(f"Result {i+1}: {doc[:200]}...")
    
    logger.info("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
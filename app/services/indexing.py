import time
import logging
from typing import Dict, Any

from werkzeug.exceptions import InternalServerError

logger = logging.getLogger(__name__)


class IndexingService:
    """Service for indexing documents into Milvus"""
    
    def __init__(self, milvus_manager, embedding_model):
        self.milvus_manager = milvus_manager
        self.embedding_model = embedding_model
    
    def index_document(self, text: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Index a single document with embedding generation and storage
        
        Args:
            text: Document text to index
            metadata: Optional metadata dictionary
            
        Returns:
            Dictionary with indexing result
        """
        try:
            # Generate embedding
            embeddings = self.embedding_model.encode([text])
            if len(embeddings) == 0:
                raise InternalServerError("Failed to generate embedding")
            
            embedding = embeddings[0].tolist()
            
            # Prepare entity for Milvus
            entity = {
                "text": text,
                "embedding": embedding,
                "created_at": int(time.time()),
                "metadata": metadata or {}
            }
            
            # Insert into Milvus
            with self.milvus_manager.get_collection() as collection:
                insert_result = collection.insert([entity])
                collection.flush()
                
            doc_id = str(insert_result.primary_keys[0])
            logger.info(f"Document indexed successfully: ID {doc_id}")
            
            return {
                "success": True,
                "id": doc_id,
                "embedding_dim": len(embedding),
                "message": "Document indexed successfully"
            }
            
        except Exception as e:
            logger.error(f"Document indexing failed: {e}")
            raise InternalServerError(f"Indexing failed: {str(e)}")
    
    def batch_index_documents(self, documents: list) -> Dict[str, Any]:
        """
        Index multiple documents in batch
        
        Args:
            documents: List of dicts with 'text' and optional 'metadata'
            
        Returns:
            Dictionary with batch indexing results
        """
        try:
            texts = [doc['text'] for doc in documents]
            embeddings = self.embedding_model.encode(texts)
            
            if len(embeddings) != len(texts):
                raise InternalServerError("Embedding count mismatch")
            
            # Prepare entities
            entities = []
            timestamp = int(time.time())
            
            for i, doc in enumerate(documents):
                entity = {
                    "text": doc['text'],
                    "embedding": embeddings[i].tolist(),
                    "created_at": timestamp,
                    "metadata": doc.get('metadata', {})
                }
                entities.append(entity)
            
            # Batch insert into Milvus
            with self.milvus_manager.get_collection() as collection:
                insert_result = collection.insert(entities)
                collection.flush()
            
            doc_ids = [str(pk) for pk in insert_result.primary_keys]
            logger.info(f"Batch indexed {len(doc_ids)} documents")
            
            return {
                "success": True,
                "indexed_count": len(doc_ids),
                "document_ids": doc_ids,
                "message": f"Successfully indexed {len(doc_ids)} documents"
            }
            
        except Exception as e:
            logger.error(f"Batch indexing failed: {e}")
            raise InternalServerError(f"Batch indexing failed: {str(e)}")
    
    def delete_document(self, doc_id: str) -> Dict[str, Any]:
        """
        Delete a document by ID
        
        Args:
            doc_id: Document ID to delete ('*' for all documents)
            
        Returns:
            Dictionary with deletion result
        """
        try:
            with self.milvus_manager.get_collection() as collection:
                if doc_id == '*':
                    # Delete all documents (admin operation)
                    delete_result = collection.delete(expr="id >= 0")
                    message = "All documents deleted"
                else:
                    # Delete specific document
                    numeric_id = int(doc_id)  # Validate numeric ID
                    delete_result = collection.delete(expr=f"id == {numeric_id}")
                    message = f"Document {doc_id} deleted"
                
                collection.flush()
                
                logger.info(f"Deletion completed: {message}")
                
                return {
                    "success": True,
                    "message": message,
                    "deleted_count": delete_result.delete_count
                }
                
        except ValueError:
            raise ValueError("Document ID must be numeric or '*'")
        except Exception as e:
            logger.error(f"Document deletion failed: {e}")
            raise InternalServerError(f"Deletion failed: {str(e)}")
    
    def get_document_count(self) -> int:
        """Get total number of documents in collection"""
        try:
            with self.milvus_manager.get_collection() as collection:
                return collection.num_entities
        except Exception as e:
            logger.error(f"Failed to get document count: {e}")
            return 0
import logging
from typing import List, Dict, Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.exceptions import InternalServerError

from utils.validation import sanitize_utf8_text

logger = logging.getLogger(__name__)


class SearchService:
    """Service for semantic search with ranking and reranking"""
    
    def __init__(self, milvus_manager, embedding_model):
        self.milvus_manager = milvus_manager
        self.embedding_model = embedding_model
    
    def search_documents(self, query: str, top_k: int = 5, rerank: bool = True) -> Dict[str, Any]:
        """
        Perform semantic search with optional reranking
        
        Args:
            query: Search query text
            top_k: Number of top results to return
            rerank: Whether to apply cosine similarity reranking
            
        Returns:
            Dictionary with search results
        """
        try:
            # Check if collection has documents
            with self.milvus_manager.get_collection() as collection:
                if collection.num_entities == 0:
                    return {
                        "message": "No documents found",
                        "results": [],
                        "query": query,
                        "total_found": 0
                    }
            
            # Generate query embedding
            query_embeddings = self.embedding_model.encode([query])
            if len(query_embeddings) == 0:
                raise InternalServerError("Failed to generate query embedding")
            
            query_embedding = query_embeddings[0].tolist()
            
            # Perform vector search
            results = self._vector_search(query_embedding, top_k, rerank)
            
            # Process and format results
            formatted_results = self._format_search_results(results, query_embedding, rerank)
            
            return {
                "message": "Search completed",
                "results": formatted_results[:top_k],
                "query": query,
                "total_found": len(formatted_results)
            }
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise InternalServerError(f"Search failed: {str(e)}")
    
    def _vector_search(self, query_embedding: List[float], top_k: int, rerank: bool) -> List:
        """Perform vector search in Milvus"""
        search_limit = min(top_k * 2, 20) if rerank else top_k
        
        search_params = {
            "metric_type": "COSINE",
            "params": {"ef": 100}
        }
        
        with self.milvus_manager.get_collection() as collection:
            search_results = collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=search_limit,
                output_fields=["id", "text", "created_at", "metadata", "embedding"]
            )
        
        return search_results
    
    def _format_search_results(self, search_results, query_embedding: List[float], rerank: bool) -> List[Dict]:
        """Format and optionally rerank search results"""
        results = []
        document_embeddings = []
        
        for hits in search_results:
            for hit in hits:
                entity = hit.entity
                text = sanitize_utf8_text(getattr(entity, 'text', ''))
                embedding = getattr(entity, 'embedding', []) if entity else []
                
                if text and embedding:
                    result = {
                        'id': str(hit.id),
                        'text': text,
                        'score': float(hit.distance),
                        'created_at': getattr(entity, 'created_at', 0) if entity else 0,
                        'metadata': getattr(entity, 'metadata', {}) if entity else {}
                    }
                    results.append(result)
                    
                    if rerank:
                        document_embeddings.append(embedding)
        
        # Apply reranking if requested and we have multiple results
        if rerank and document_embeddings and len(document_embeddings) > 1:
            results = self._rerank_results(results, document_embeddings, query_embedding)
        
        return results
    
    def _rerank_results(self, results: List[Dict], doc_embeddings: List, query_embedding: List[float]) -> List[Dict]:
        """Rerank results using cosine similarity"""
        try:
            similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
            ranked_indices = np.argsort(similarities)[::-1]  # Descending order
            
            reranked_results = []
            for i in ranked_indices:
                result = results[i].copy()
                result['similarity_score'] = float(similarities[i])
                reranked_results.append(result)
            
            return reranked_results
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return results  # Return original results if reranking fails
    
    def find_similar_documents(self, text: str, threshold: float = 0.95) -> List[Dict]:
        """
        Find documents similar to given text (useful for duplicate detection)
        
        Args:
            text: Text to find similar documents for
            threshold: Similarity threshold (0.0 to 1.0)
            
        Returns:
            List of similar documents above threshold
        """
        try:
            # Generate embedding for input text
            embeddings = self.embedding_model.encode([text])
            if len(embeddings) == 0:
                return []
            
            embedding = embeddings[0].tolist()
            
            # Search for similar documents
            search_results = self._vector_search(embedding, top_k=10, rerank=True)
            formatted_results = self._format_search_results(search_results, embedding, rerank=True)
            
            # Filter by similarity threshold
            similar_docs = []
            for result in formatted_results:
                similarity = result.get('similarity_score', 0.0)
                if similarity >= threshold:
                    similar_docs.append(result)
            
            return similar_docs
            
        except Exception as e:
            logger.error(f"Similar document search failed: {e}")
            return []
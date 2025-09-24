import json
import logging
from typing import Dict, Any, Generator

from openai import OpenAI
from werkzeug.exceptions import InternalServerError

from utils.validation import sanitize_utf8_text

logger = logging.getLogger(__name__)


class CompletionService:
    """Service for RAG-based completions using OpenAI-compatible API"""
    
    def __init__(self, config, search_service):
        self.config = config
        self.search_service = search_service
        self._client = None
    
    @property
    def client(self):
        """Lazy initialization of OpenAI client"""
        if self._client is None:
            self._client = OpenAI(
                api_key=self.config.OPENAI_API_KEY,
                base_url=self.config.OPENAI_BASE_URL
            )
        return self._client
    
    def generate_completion(self, query: str, **params) -> Dict[str, Any]:
        """
        Generate RAG-based completion for a query
        
        Args:
            query: User query
            **params: Additional parameters (temperature, max_tokens, etc.)
            
        Returns:
            Dictionary with completion response
        """
        try:
            # Extract parameters with defaults
            stream = params.get('stream', False)
            temperature = params.get('temperature', self.config.TEMPERATURE)
            max_tokens = params.get('max_tokens', self.config.MAX_TOKENS)
            top_p = params.get('top_p', self.config.TOP_P)
            
            # Retrieve relevant documents
            search_results = self.search_service.search_documents(
                query=query, 
                top_k=self.config.TOP_K,
                rerank=True
            )
            
            # Check if we have relevant documents
            if not search_results['results']:
                return {
                    "response": "No relevant documents found for your query.",
                    "sources": [],
                    "query": query,
                    "stream": False
                }
            
            # Prepare context from retrieved documents
            context = self._prepare_context(search_results['results'])
            
            # Generate messages
            messages = self._prepare_messages(query, context)
            
            # Log the prompt for debugging
            logger.info(f"Messages for completion: {messages}")
            logger.info(f"Generated prompt for query: {query}")
            
            # Generate completion
            if stream:
                return self._generate_streaming_completion(
                    messages, temperature, max_tokens, top_p, search_results['results']
                )
            else:
                return self._generate_sync_completion(
                    messages, temperature, max_tokens, top_p, search_results['results']
                )
                
        except Exception as e:
            logger.error(f"Completion generation failed: {e}")
            raise InternalServerError(f"Completion failed: {str(e)}")
    
    def _prepare_context(self, documents: list) -> str:
        """Prepare context string from retrieved documents"""
        context_parts = []
        for doc in documents:
            text = sanitize_utf8_text(doc['text'])
            if text:
                context_parts.append(text)
        return "\n\n".join(context_parts)
    
    def _prepare_messages(self, query: str, context: str) -> list:
        """Prepare messages for the LLM"""
        system_message = self.config.SYSTEM_PROMPT
        user_message = f"### Context\nจากเอกสารต่อไปนี้:\n\n{context}\n\n### Instruction\nจงตอบคำถาม: {query}"
        
        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]
    
    def _generate_sync_completion(self, messages: list, temperature: float, 
                                max_tokens: int, top_p: float, sources: list) -> Dict[str, Any]:
        """Generate synchronous completion"""
        response = self.client.chat.completions.create(
            model=self.config.OPENAI_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=["<|im_end|>"],
            stream=False
        )
        
        response_content = response.choices[0].message.content or "No response generated."
        response_content = sanitize_utf8_text(response_content)
        
        return {
            "response": response_content,
            "sources": [{"id": doc['id'], "score": doc.get('score', 0.0)} for doc in sources],
            "stream": False
        }
    
    def _generate_streaming_completion(self, messages: list, temperature: float,
                                     max_tokens: int, top_p: float, sources: list) -> Dict[str, Any]:
        """Generate streaming completion"""
        try:
            response = self.client.chat.completions.create(
                model=self.config.OPENAI_MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=["<|im_end|>"],
                stream=True
            )
            
            return {
                "stream_generator": self._create_stream_generator(response, sources),
                "sources": [{"id": doc['id'], "score": doc.get('score', 0.0)} for doc in sources],
                "stream": True
            }
            
        except Exception as e:
            logger.error(f"Streaming completion failed: {e}")
            raise InternalServerError(f"Streaming failed: {str(e)}")
    
    def _create_stream_generator(self, response, sources: list) -> Generator[str, None, None]:
        """Create a generator for streaming responses"""
        try:
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    content = sanitize_utf8_text(chunk.choices[0].delta.content)
                    yield f"data: {json.dumps({'content': content}, ensure_ascii=False)}\n\n"
            
            # Send sources at the end
            yield f"data: {json.dumps({'sources': sources}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"data: {json.dumps({'error': 'Stream interrupted'}, ensure_ascii=False)}\n\n"
    
    def check_documents_available(self) -> bool:
        """Check if any documents are available for RAG"""
        try:
            # Try a simple search to see if documents exist
            test_results = self.search_service.search_documents("test", top_k=1)
            return len(test_results.get('results', [])) > 0
        except Exception as e:
            logger.error(f"Failed to check document availability: {e}")
            return False
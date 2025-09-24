"""Milvus database connection and collection management."""

import time
import logging
from contextlib import contextmanager
from threading import Lock

from pymilvus import connections, Collection, FieldSchema, CollectionSchema, utility, DataType
from werkzeug.exceptions import InternalServerError

logger = logging.getLogger(__name__)


class MilvusManager:
    """Thread-safe Milvus connection and collection manager"""
    
    def __init__(self, config):
        self.config = config
        self.collection_name = "document_embeddings"
        self.collection = None
        self._lock = Lock()
        self._connected = False
        
    def connect(self):
        """Establish connection to Milvus with retry logic"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                connections.connect(
                    "default", 
                    host=self.config.MILVUS_HOST, 
                    port=self.config.MILVUS_PORT,
                    timeout=self.config.MILVUS_TIMEOUT
                )
                self._connected = True
                logger.info("Successfully connected to Milvus")
                return
            except Exception as e:
                logger.error(f"Milvus connection attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    logger.exception("Failed to connect to Milvus after all retries")
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff
    
    def initialize_collection(self):
        """Initialize Milvus collection with error handling"""
        if not self._connected:
            self.connect()
            
        with self._lock:
            try:
                if utility.has_collection(self.collection_name):
                    self.collection = Collection(self.collection_name)
                    logger.info(f"Collection '{self.collection_name}' loaded")
                else:
                    self._create_collection()
                
                # Ensure collection is loaded
                self.collection.load()
                    
            except Exception as e:
                logger.error(f"Failed to initialize collection: {e}")
                raise InternalServerError(f"Database initialization failed: {str(e)}")
    
    def _create_collection(self):
        """Create new Milvus collection"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.config.EMBEDDING_DIM),
            FieldSchema(name="created_at", dtype=DataType.INT64),  # Unix timestamp
            FieldSchema(name="metadata", dtype=DataType.JSON)  # For additional document metadata
        ]
        
        schema = CollectionSchema(fields, "Document embeddings collection")
        self.collection = Collection(self.collection_name, schema)
        
        # Create optimized index
        index_params = {
            "metric_type": "COSINE",
            "index_type": "HNSW",
            "params": {"M": 16, "efConstruction": 200}
        }
        self.collection.create_index("embedding", index_params)
        logger.info(f"Collection '{self.collection_name}' created with HNSW index")
    
    @contextmanager
    def get_collection(self):
        """Context manager for safe collection access"""
        if not self.collection:
            self.initialize_collection()
        yield self.collection
    
    def is_healthy(self):
        """Check if Milvus connection and collection are healthy"""
        try:
            with self.get_collection() as collection:
                collection.num_entities  # This will raise if connection is bad
                return True
        except Exception:
            return False
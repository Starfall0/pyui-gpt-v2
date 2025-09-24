import os
import logging
import signal
import sys
import gc
import time
from dotenv import load_dotenv
from flask import Flask
from flask_cors import CORS
import torch

# Load environment variables
load_dotenv()

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='{"timestamp": "%(asctime)s", "name": "%(name)s", "level": "%(levelname)s", "message": "%(message)s"}',
    encoding='utf-8',
    force=True,
)
logger = logging.getLogger(__name__)

# Import custom modules
from models.config import Config
from models.milvus import MilvusManager
from models.embeddings import EmbeddingModel
from services.indexing import IndexingService
from services.search import SearchService
from services.completions import CompletionService
from api.routes import create_routes
from utils.metrics import metrics


class Application:
    """Main application class for P'Yui GPT"""
    
    def __init__(self):
        self.config = Config()
        self.app = None
        self.milvus_manager = None
        self.embedding_model = None
        self.indexing_service = None
        self.search_service = None
        self.completion_service = None
        
    def create_app(self):
        """Create and configure Flask application"""
        # Initialize Flask app
        self.app = Flask(__name__)
        self.app.config['JSON_AS_ASCII'] = False
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max request size
        
        # Enable CORS if configured
        if self.config.ENABLE_CORS:
            CORS(self.app)
        
        # Initialize components
        self._initialize_components()
        
        # Create and register routes
        create_routes(
            self.app, 
            self.config, 
            self.indexing_service,
            self.search_service, 
            self.completion_service,
            self.milvus_manager
        )
        
        # Set application start time for metrics
        self.app.start_time = time.time()
        
        return self.app
    
    def _initialize_components(self):
        """Initialize all application components"""
        logger.info("Initializing P'Yui GPT components...")
        
        # Initialize Milvus manager
        self.milvus_manager = MilvusManager(self.config)
        self.milvus_manager.initialize_collection()
        
        # Initialize embedding model
        self.embedding_model = EmbeddingModel(
            self.config.EMBEDDING_MODEL,
            self.config.EMBEDDING_DIM
        )
        
        # Pre-load embedding model if configured
        if self.config.PRELOAD_MODEL:
            logger.info("Pre-loading embedding model...")
            self.embedding_model.encode(["test"])
        
        # Initialize services
        self.indexing_service = IndexingService(self.milvus_manager, self.embedding_model)
        self.search_service = SearchService(self.milvus_manager, self.embedding_model)
        self.completion_service = CompletionService(self.config, self.search_service)
        
        logger.info("All components initialized successfully")
    
    def setup_signal_handlers(self):
        """Setup graceful shutdown signal handlers"""
        def signal_handler(sig, frame):
            logger.info("Shutting down gracefully...")
            self._cleanup()
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def _cleanup(self):
        """Clean up resources on shutdown"""
        try:
            # Clean up GPU memory if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Force garbage collection
            gc.collect()
            
            logger.info("Cleanup completed")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
    
    def run(self):
        """Run the application"""
        if not self.app:
            raise RuntimeError("Application not created. Call create_app() first.")
        
        self.setup_signal_handlers()
        
        # Log startup information
        logger.info(f"Starting P'Yui GPT on port {self.config.PORT}")
        logger.info(f"Debug mode: {self.config.DEBUG}")
        logger.info(f"CORS enabled: {self.config.ENABLE_CORS}")
        logger.info(f"API key required: {bool(self.config.API_KEY)}")
        
        if self.config.DEBUG:
            logger.warning("Running in DEBUG mode - not suitable for production!")
            self.app.run(
                host="0.0.0.0", 
                port=self.config.PORT, 
                debug=True
            )
        else:
            # Production mode - use threaded mode for better concurrency
            self.app.run(
                host="0.0.0.0", 
                port=self.config.PORT, 
                debug=False, 
                threaded=True
            )


# Create the application factory function for WSGI servers
def create_app():
    """Application factory function for WSGI servers like Gunicorn"""
    app_instance = Application()
    return app_instance.create_app()


# Main execution
if __name__ == "__main__":
    try:
        app_instance = Application()
        app_instance.create_app()
        app_instance.run()
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.exception(f"Application failed to start: {e}")
        sys.exit(1)
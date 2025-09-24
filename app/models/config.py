"""Configuration management for P'Yui GPT."""

import os


class Config:
    """Centralized configuration management"""
    
    # Milvus Configuration
    MILVUS_HOST = os.getenv('MILVUS_HOST', 'milvus')
    MILVUS_PORT = int(os.getenv('MILVUS_PORT', 19530))
    MILVUS_TIMEOUT = int(os.getenv('MILVUS_TIMEOUT', 30))
    
    # Embedding Configuration
    EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'BAAI/bge-m3')
    EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', 1024))
    
    # Text Processing Limits
    MAX_TEXT_LENGTH = int(os.getenv('MAX_TEXT_LENGTH', 8192))
    
    # RAG Configuration
    TOP_K = int(os.getenv('TOP_K', 2))
    
    # OpenAI API Configuration
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://api.opentyphoon.ai/v1')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'typhoon-v2.1-12b-instruct')
    SYSTEM_PROMPT = os.getenv('SYSTEM_PROMPT')
    TEMPERATURE = float(os.getenv('TEMPERATURE', 0.7))
    MAX_TOKENS = int(os.getenv('MAX_TOKENS', 1000))
    TOP_P = float(os.getenv('TOP_P', 0.9))

    # Security and Rate Limiting
    API_KEY = os.getenv('API_KEY')
    ENABLE_CORS = os.getenv('ENABLE_CORS', 'false').lower() == 'true'
    
    # Performance Settings
    PRELOAD_MODEL = os.getenv('PRELOAD_MODEL', 'false').lower() == 'true'
    
    # Server Configuration
    PORT = int(os.getenv('PORT', 5000))
    DEBUG = os.getenv('DEBUG', 'false').lower() == 'true'
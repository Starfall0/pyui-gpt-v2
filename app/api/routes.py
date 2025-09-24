import json
import time
import logging
from functools import wraps

from flask import request, jsonify, Response
from werkzeug.exceptions import BadRequest

from utils.validation import (
    validate_json_payload, validate_text, validate_search_params,
    validate_completion_params, validate_numeric_id
)
from utils.metrics import track_metrics, metrics

logger = logging.getLogger(__name__)

def create_routes(app, config, indexing_service, search_service, completion_service, milvus_manager):
    """Create and register all API routes"""
    
    def require_api_key(f):
        """API key authentication decorator"""
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if config.API_KEY:
                auth_header = request.headers.get('Authorization')
                if not auth_header or not auth_header.startswith('Bearer '):
                    return jsonify({"error": "Missing or invalid authorization header"}), 401
                
                token = auth_header.split(' ')[1]
                if token != config.API_KEY:
                    return jsonify({"error": "Invalid API key"}), 401
                    
            return f(*args, **kwargs)
        return decorated_function
    
    @app.route("/", methods=["GET"])
    def index():
        """Root endpoint"""
        return jsonify({
            "message": "P'Yui GPT API",
            "version": "1.0.0",
            "endpoints": {
                "health": "GET /health",
                "index": "POST /index",
                "search": "POST /search", 
                "completions": "POST /completions",
                "query": "POST /query",
                "delete": "DELETE /delete/<doc_id>",
                "metrics": "GET /metrics"
            }
        })
    
    @app.route("/health", methods=["GET"])
    def health_check():
        """Health check endpoint"""
        try:
            database_healthy = milvus_manager.is_healthy()
            embedding_loaded = indexing_service.embedding_model.is_loaded()
            
            status = "healthy" if database_healthy else "unhealthy"
            
            return jsonify({
                "status": status,
                "timestamp": time.time(),
                "version": "1.0.0",
                "components": {
                    "database": "up" if database_healthy else "down",
                    "embedding_model": "loaded" if embedding_loaded else "not_loaded"
                }
            }), 200 if database_healthy else 503
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return jsonify({
                "status": "unhealthy",
                "error": str(e)
            }), 503
    
    @app.route("/metrics", methods=["GET"])
    # @require_api_key
    def get_metrics():
        """Get application metrics"""
        stats = metrics.get_stats()
        stats["document_count"] = indexing_service.get_document_count()
        return jsonify(stats)
    
    @app.route("/index", methods=["POST"])
    # @require_api_key
    @track_metrics
    def index_text():
        """Index text documents"""
        try:
            data = validate_json_payload(request.get_json(), required_fields=["text"])
            text = validate_text(data["text"], config.MAX_TEXT_LENGTH)
            metadata = data.get("metadata", {})
            
            result = indexing_service.index_document(text, metadata)
            
            return jsonify(result), 201
            
        except BadRequest as e:
            logger.error(f"Indexing failed: {e}")
            return jsonify({"error": "Client error", "message": str(e)}), 400
        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            return jsonify({"error": "Internal server error", "message": str(e)}), 500
    
    @app.route("/search", methods=["POST"])
    # @require_api_key
    @track_metrics
    def search_documents():
        """Search documents"""
        try:
            data = validate_json_payload(request.get_json(), required_fields=["query"])
            query, top_k = validate_search_params(data)
            
            results = search_service.search_documents(query, top_k)
            
            return jsonify(results)
            
        except BadRequest as e:
            logger.error(f"Search failed: {e}")
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return jsonify({"error": "Internal server error", "message": str(e)}), 500
    
    @app.route("/completions", methods=["POST"])
    @app.route("/query", methods=["POST"])
    # @require_api_key
    @track_metrics
    def completions():
        """Generate RAG-based completions"""
        try:
            # Handle JSON with explicit UTF-8 encoding
            if request.is_json:
                data = request.get_json(force=True)
            else:
                try:
                    data = request.get_json()
                except (UnicodeDecodeError, json.JSONDecodeError) as e:
                    raise BadRequest("Invalid JSON or encoding")
            
            # Validate and extract parameters
            params = validate_completion_params(data)
            
            # Generate completion
            result = completion_service.generate_completion(**params)
            
            # Handle streaming response
            if result.get("stream", False):
                def generate():
                    yield from result["stream_generator"]
                
                return Response(generate(), mimetype="text/event-stream; charset=utf-8")
            else:
                # Return JSON response with proper UTF-8 encoding
                return Response(
                    json.dumps(result, ensure_ascii=False),
                    content_type="application/json; charset=utf-8"
                )
                
        except BadRequest as e:
            logger.error(f"Completion failed: {e}")
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.error(f"Completion failed: {e}")
            return jsonify({
                "error": "Internal server error", 
                "message": "A server-side error occurred. Please try again later."
            }), 500
    
    @app.route("/delete/<doc_id>", methods=["DELETE"])
    @require_api_key
    @track_metrics
    def delete_documents(doc_id: str):
        """Delete documents"""
        try:
            # Validate document ID
            if doc_id != '*':
                validate_numeric_id(doc_id)
            
            result = indexing_service.delete_document(doc_id)
            
            return jsonify(result)
            
        except ValueError as e:
            logger.error(f"Delete failed: {e}")
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return jsonify({"error": "Internal server error", "message": str(e)}), 500
    
    # Error handlers
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({"error": "Bad request", "message": str(error.description)}), 400

    @app.errorhandler(401)
    def unauthorized(error):
        return jsonify({"error": "Unauthorized"}), 401

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "Not found"}), 404

    @app.errorhandler(429)
    def rate_limited(error):
        return jsonify({"error": "Rate limit exceeded", "message": str(error.description)}), 429

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({"error": "Internal server error"}), 500
    
    return app
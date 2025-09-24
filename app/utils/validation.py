from werkzeug.exceptions import BadRequest


def validate_text(text: str, max_length: int) -> str:
    """Validate and sanitize text input"""
    if not text or not text.strip():
        raise BadRequest("Text cannot be empty")
    
    text = text.strip()
    if len(text) > max_length:
        raise BadRequest(f"Text too long. Maximum {max_length} characters allowed")
    
    return text


def validate_json_payload(data: dict, required_fields: list = None) -> dict:
    """Validate JSON payload and check required fields"""
    if not data:
        raise BadRequest("JSON payload required")
    
    if required_fields:
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            raise BadRequest(f"Missing required fields: {', '.join(missing_fields)}")
    
    return data


def validate_numeric_id(doc_id: str) -> int:
    """Validate document ID is numeric"""
    if doc_id == '*':
        return None  # Special case for delete all
    
    try:
        return int(doc_id)
    except ValueError:
        raise BadRequest("Document ID must be numeric")


def validate_search_params(data: dict) -> tuple:
    """Validate search parameters and return processed values"""
    query = validate_text(data.get("query"), 512)  # Default max query length
    top_k = min(data.get("top_k", 5), 20)  # Limit to 20 max
    
    return query, top_k


def validate_completion_params(data: dict) -> dict:
    """Validate and normalize completion parameters"""
    params = {}
    
    # Required parameters
    params['query'] = validate_text(data.get("prompt", ""), 512)
    
    # Optional parameters with validation
    params['stream'] = data.get("stream", False)
    params['temperature'] = max(0.0, min(2.0, data.get("temperature", 0.7)))
    params['max_tokens'] = min(data.get("max_tokens", 1000), 4000)
    params['top_p'] = max(0.0, min(1.0, data.get("top_p", 0.9)))
    
    return params


def sanitize_utf8_text(text) -> str:
    """Sanitize and ensure proper UTF-8 encoding"""
    if isinstance(text, bytes):
        return text.decode('utf-8', errors='replace')
    return str(text) if text is not None else ""
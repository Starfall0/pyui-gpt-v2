import time
from functools import wraps
from threading import Lock


class Metrics:
    """Thread-safe metrics tracking"""
    
    def __init__(self):
        self.requests = 0
        self.errors = 0
        self.processing_times = []
        self._lock = Lock()
        self.start_time = time.time()
    
    def record_request(self, processing_time: float, error: bool = False):
        """Record a request with its processing time and error status"""
        with self._lock:
            self.requests += 1
            if error:
                self.errors += 1
            self.processing_times.append(processing_time)
            
            # Keep only recent metrics to prevent memory bloat
            if len(self.processing_times) > 1000:
                self.processing_times = self.processing_times[-500:]
    
    def get_stats(self) -> dict:
        """Get current metrics statistics"""
        with self._lock:
            avg_processing_time = (
                sum(self.processing_times) / len(self.processing_times)
                if self.processing_times else 0
            )
            
            return {
                "total_requests": self.requests,
                "total_errors": self.errors,
                "error_rate": self.errors / max(self.requests, 1),
                "avg_processing_time": avg_processing_time,
                "uptime": time.time() - self.start_time,
                "recent_requests": len(self.processing_times)
            }
    
    def reset(self):
        """Reset all metrics (useful for testing)"""
        with self._lock:
            self.requests = 0
            self.errors = 0
            self.processing_times = []
            self.start_time = time.time()


# Global metrics instance
metrics = Metrics()


def track_metrics(f):
    """
    Decorator to track request metrics.
    Records processing time and error status for wrapped functions.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        start_time = time.time()
        error = False
        try:
            return f(*args, **kwargs)
        except Exception as e:
            error = True
            raise  # Re-raise the exception after recording
        finally:
            processing_time = time.time() - start_time
            metrics.record_request(processing_time, error)
    
    return decorated_function
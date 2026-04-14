import time
import random
import threading
from functools import wraps

_bedrock_semaphore = threading.Semaphore(1)

def bedrock_retry(max_retries=6, base_delay=2.0):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    err = type(e).__name__
                    if "ServiceUnavailableException" in err or "ThrottlingException" in err:
                        if attempt == max_retries - 1:
                            raise
                        wait = (base_delay ** attempt) + random.uniform(0, 1)
                        print(f"[Bedrock] {err} in {func.__name__}, "
                              f"retry {attempt+1}/{max_retries} in {wait:.1f}s")
                        time.sleep(wait)
                    else:
                        raise
        return wrapper
    return decorator

def bedrock_converse(client, **kwargs):
    @bedrock_retry(max_retries=6, base_delay=2.0)
    def _call():
        with _bedrock_semaphore:
            return client.converse(**kwargs)
    return _call()

def bedrock_invoke(client, **kwargs):
    @bedrock_retry(max_retries=6, base_delay=2.0)
    def _call():
        with _bedrock_semaphore:
            return client.invoke_model(**kwargs)
    return _call()

import logging
from collections import deque
from threading import Lock
from time import monotonic

import httpx
from fastapi import APIRouter, HTTPException
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.querying.query import run_query
from app.schemas import QueryRequest, QueryResponse
from app.config import settings


router = APIRouter(tags=["RAG"])
logger = logging.getLogger(__name__)
demo_requests = deque()
demo_lock = Lock()


def enforce_demo_limit():
    if not settings.public_demo:
        return

    now = monotonic()
    with demo_lock:
        while demo_requests and now - demo_requests[0] >= 86400:
            demo_requests.popleft()
        if len(demo_requests) >= 40 or sum(now - t < 60 for t in demo_requests) >= 5:
            raise HTTPException(status_code=429, detail="The public demo rate limit has been reached. Please try later.")
        demo_requests.append(now)


@router.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Retrieve relevant paragraphs and generate a grounded answer."""
    enforce_demo_limit()
    try:
        result = run_query(request.question)
        return QueryResponse.model_validate(result)
    except (httpx.TimeoutException, TimeoutError) as exc:
        logger.warning("Query service timed out: %s", type(exc).__name__)
        raise HTTPException(status_code=504, detail="A query service timed out.") from None
    except (httpx.HTTPError, ResponseHandlingException, UnexpectedResponse) as exc:
        logger.warning("Query service failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="A query service is unavailable.") from None
    except Exception as exc:
        # Never expose raw provider exceptions or credentials to API callers.
        logger.error("Query failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Unable to complete the query.") from None

import logging

import httpx
from fastapi import APIRouter, HTTPException
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.querying.query import run_query
from app.schemas import QueryRequest, QueryResponse


router = APIRouter(tags=["RAG"])
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Retrieve relevant paragraphs and generate a grounded answer."""
    try:
        result = run_query(request.question, scope=request.scope)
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

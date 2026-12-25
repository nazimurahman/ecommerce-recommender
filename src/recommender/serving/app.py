"""
FastAPI application entrypoint.

Endpoints:
- GET /health: liveness probe.
- GET /ready: readiness probe (checks model loaded).
- POST /v1/recommendations: main recommendation endpoint.
- GET /metrics: Prometheus metrics exposition.

Middleware:
- CORS for browser clients.
- Request context for tracing.
- Rate limiting per client IP.
"""

from __future__ import annotations

import time
from typing import List

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from recommender.__version__ import __version__
from recommender.config import config
from recommender.logging_config import get_logger
from recommender.monitoring.metrics import LATENCY, RECOMMENDATIONS, REQUESTS
from recommender.serving.cache import get_cache
from recommender.serving.dependencies import get_predictor
from recommender.serving.middleware import RequestContextMiddleware
from recommender.serving.rate_limit import RateLimitMiddleware
from recommender.serving.schemas import (
    ItemScore,
    RecommendationRequest,
    RecommendationResponse,
)
from recommender.serving.auth import verify_api_key

logger = get_logger(__name__)

app = FastAPI(
    title="E-Commerce Recommender API",
    version=__version__,
    description="Production-grade recommendation service",
)

# CORS: restrict origins in production via environment variable.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request context for tracing.
app.add_middleware(RequestContextMiddleware)

# Rate limiting.
app.add_middleware(RateLimitMiddleware, capacity=config.serving.rate_limit, refill_rate=10.0)


@app.get("/health")
async def health() -> dict:
    """Liveness probe: returns 200 if the process is alive."""
    return {"status": "healthy"}


@app.get("/ready")
async def ready() -> dict:
    """Readiness probe: returns 200 if the model is loaded."""
    try:
        predictor = get_predictor()
    except HTTPException:
        return {"status": "not_ready"}
    return {"status": "ready" if predictor.model is not None else "not_ready"}


@app.post("/v1/recommendations", response_model=RecommendationResponse)
async def get_recommendations(
    request: RecommendationRequest,
    predictor=Depends(get_predictor),
    api_key: str = Depends(verify_api_key),
) -> RecommendationResponse:
    """Main recommendation endpoint."""
    start = time.time()
    REQUESTS.labels(endpoint="recommendations").inc()
    cache = get_cache()
    cache_key = f"{request.user_id}:{request.k}:{request.category or ''}"

    # Try cache first.
    cached = cache.get(cache_key)
    if cached:
        return RecommendationResponse(**cached)

    try:
        items = predictor.predict(request.user_id, top_k=request.k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("prediction_failed", user_id=request.user_id, error=str(exc))
        raise HTTPException(status_code=500, detail="Prediction failed")

    response = RecommendationResponse(
        user_id=request.user_id,
        model_version=__version__,
        recommendations=[
            ItemScore(item_id=item, score=1.0, rank=rank)
            for rank, item in enumerate(items, start=1)
        ],
    )

    # Cache response.
    cache.set(cache_key, response.model_dump(), ttl=config.serving.cache_ttl)

    # Metrics.
    LATENCY.labels(endpoint="recommendations").observe(time.time() - start)
    RECOMMENDATIONS.inc(len(items))
    return response


@app.get("/metrics")
async def metrics() -> str:
    """Prometheus metrics endpoint."""
    from prometheus_client import generate_latest

    return generate_latest().decode()
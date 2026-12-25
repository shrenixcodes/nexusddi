from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.routes import drugs, health, interactions, model, network, polypharmacy
from app.core.config import get_settings
from app.core.logging import configure_logging

settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(
    title="NexusDDI API",
    description=(
        "Research prototype API for drug-drug interaction and polypharmacy "
        "risk prediction. Not a medical device; not for clinical use."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


app.include_router(health.router)
app.include_router(drugs.router, prefix="/api/v1")
app.include_router(network.router, prefix="/api/v1")
app.include_router(interactions.router, prefix="/api/v1")
app.include_router(polypharmacy.router, prefix="/api/v1")
app.include_router(model.router, prefix="/api/v1")

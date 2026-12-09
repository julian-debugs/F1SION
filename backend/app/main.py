"""F1SION backend application entrypoint.

Configures the FastAPI application instance, CORS middleware policies,
and registers API routers for telemetry and machine learning services.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import SHUTDOWN_HEADER, allowed_origins

app = FastAPI(
    title="F1SION",
    description="Beyond the race. Into the data. An F1 analytics, prediction and simulation platform.",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS: explicit local origins only (no wildcard, no cookies are used).
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", SHUTDOWN_HEADER],
)

# Register API routes
app.include_router(router)


@app.get("/", tags=["Root"])
def root() -> dict[str, str]:
    """Root metadata endpoint providing links to documentation and health check."""
    return {
        "project": "F1SION",
        "tagline": "Beyond the race. Into the data.",
        "version": "0.1.0",
        "status": "operational",
        "documentation": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)

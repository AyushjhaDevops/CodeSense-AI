from fastapi import FastAPI

from app.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=settings.app_description,
    debug=settings.debug,
)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """Return basic application information."""
    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "message": "CodeSense AI backend is running.",
    }


@app.get("/api/v1/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Check application health."""
    return {
        "status": "healthy",
        "application": settings.app_name,
    }

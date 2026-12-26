from fastapi import FastAPI

from app.api.routes.ask import router as ask_router
from app.api.routes.documents import router as documents_router
from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    description="Enterprise Document Intelligence and RAG API",
    version="1.0.0"
)

app.include_router(ask_router, tags=["Document Q&A"])
app.include_router(documents_router, tags=["Document Management"])


@app.get("/")
def home():
    return {
        "message": "Enterprise Document Intelligence API is running",
        "status": "healthy"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
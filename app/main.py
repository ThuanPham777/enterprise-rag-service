"""Enterprise RAG Service."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import ingest, query, health

app = FastAPI(
    title="Enterprise RAG Service",
    description="AI Knowledge Assistant for internal documentation",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(health.router, tags=["Health"])
app.include_router(ingest.router, prefix="/api/v1", tags=["Ingest"])
app.include_router(query.router, prefix="/api/v1", tags=["Query"])

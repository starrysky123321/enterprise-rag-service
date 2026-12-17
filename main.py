from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from src.api.v1.routes.agent import router as agent_router
from src.api.v1.routes.auth import router as auth_router
from src.api.v1.routes.documents import router as documents_router
from src.api.v1.routes.evaluations import router as evaluations_router
from src.api.v1.routes.health import router as health_router
from src.api.v1.routes.rag import router as rag_router
from src.api.v1.routes.users import router as users_router
from src.api.v1.routes.ingestion import router as ingestion_router
from src.api.v1.routes.access import router as access_router
from src.infrastructure.database import engine
from src.settings.config import settings
from src.shared.tracing import configure_trace_logging


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        yield
    finally:
        await engine.dispose()


configure_trace_logging(settings)
app = FastAPI(
    title="Enterprise RAG Service",
    description="独立文档摄取、检索与问答 API",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(__import__("uuid").uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(health_router)
app.include_router(agent_router)
app.include_router(rag_router)
app.include_router(auth_router)
app.include_router(users_router)
app.include_router(documents_router)
app.include_router(evaluations_router)
app.include_router(ingestion_router)
app.include_router(access_router)

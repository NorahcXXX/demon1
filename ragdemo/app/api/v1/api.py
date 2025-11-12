"""
API路由聚合
"""
from fastapi import APIRouter
from app.api.v1.endpoints import text_processing, text_retrieval

api_router = APIRouter()

api_router.include_router(
    text_processing.router,
    prefix="/text",
    tags=["文本处理"]
)

api_router.include_router(
    text_retrieval.router,
    prefix="/text",
    tags=["文本检索"]
)


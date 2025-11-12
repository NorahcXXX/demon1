"""
FastAPI应用主入口
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.core.config import settings
from app.core.logging_config import app_logger
from app.api.v1.api import api_router
from app.utils.async_logger import retrieval_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时执行
    app_logger.info("应用启动中...")
    await retrieval_logger.start()
    app_logger.info("应用启动完成")
    
    yield
    
    # 关闭时执行
    app_logger.info("应用关闭中...")
    await retrieval_logger.stop()
    app_logger.info("应用关闭完成")


# 创建FastAPI应用
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="基于FastAPI和Milvus的RAG文本处理与检索系统",
    lifespan=lifespan
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(api_router, prefix="/api/v1")


@app.get("/", tags=["根路径"])
async def root():
    """根路径"""
    return {
        "message": "欢迎使用FastAPI RAG Demo",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }


@app.get("/health", tags=["健康检查"])
async def health_check():
    """健康检查接口"""
    try:
        from app.services.vector_store import vector_store
        stats = vector_store.get_collection_stats()
        return {
            "status": "healthy",
            "milvus": {
                "connected": True,
                "collection_stats": stats
            }
        }
    except Exception as e:
        app_logger.error(f"健康检查失败: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG
    )


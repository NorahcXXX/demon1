"""
应用配置模块
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """应用配置"""
    
    # 应用基础配置
    APP_NAME: str = "FastAPI RAG Demo"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Milvus配置
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION_NAME: str = "text_embeddings"
    MILVUS_DIMENSION: int = 1024  # bge-m3的向量维度
    
    # 模型路径配置（相对于项目根目录）
    BGE_M3_MODEL_PATH: str = "models/bge-m3"
    BGE_RERANKER_MODEL_PATH: str = "models/bge-reranker-base"
    
    # 文本处理配置
    CHUNK_SIZE: int = 500  # 文本块大小
    CHUNK_OVERLAP: int = 50  # 文本块重叠大小
    MAX_CHUNK_LENGTH: int = 8192  # bge-m3最大支持长度
    
    # 检索配置
    TOP_K: int = 5  # 默认返回top-k结果
    
    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/retrieval.log"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()


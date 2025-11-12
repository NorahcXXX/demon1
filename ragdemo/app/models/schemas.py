"""
Pydantic数据模型
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class TextProcessRequest(BaseModel):
    """文本处理请求模型"""
    text: str = Field(..., description="待处理的文本内容", min_length=1)
    metadata: Optional[Dict[str, Any]] = Field(None, description="可选的元数据信息")


class TextChunk(BaseModel):
    """文本块模型"""
    chunk_id: str
    text: str
    start_index: int
    end_index: int
    metadata: Optional[Dict[str, Any]] = None


class TextProcessResponse(BaseModel):
    """文本处理响应模型"""
    success: bool
    message: str
    total_chunks: int
    chunks: List[TextChunk]
    stored_count: int
    processing_time: float


class TextRetrievalRequest(BaseModel):
    """文本检索请求模型"""
    query: str = Field(..., description="查询文本", min_length=1)
    top_k: Optional[int] = Field(5, description="返回最相关的top-k个结果", ge=1, le=20)
    metadata_filter: Optional[Dict[str, Any]] = Field(None, description="可选的元数据过滤条件")


class RetrievalResult(BaseModel):
    """检索结果模型"""
    chunk_id: str
    text: str
    score: float
    metadata: Optional[Dict[str, Any]] = None


class TextRetrievalResponse(BaseModel):
    """文本检索响应模型"""
    success: bool
    message: str
    query: str
    results: List[RetrievalResult]
    total_results: int
    retrieval_time: float
    log_id: Optional[str] = None


class RetrievalLog(BaseModel):
    """检索日志模型"""
    log_id: str
    timestamp: datetime
    query: str
    top_k: int
    results: List[RetrievalResult]
    response_time: float
    metadata: Optional[Dict[str, Any]] = None


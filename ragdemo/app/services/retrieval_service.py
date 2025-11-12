"""
文本检索服务
"""
import time
from typing import List, Dict, Any, Optional
import numpy as np
from app.core.logging_config import app_logger
from app.utils.embedding import embedding_model
from app.services.vector_store import vector_store
from app.utils.async_logger import retrieval_logger
from app.models.schemas import RetrievalResult


class RetrievalService:
    """文本检索服务"""
    
    def __init__(self):
        """初始化检索服务"""
        pass
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        检索相关文本
        
        Args:
            query: 查询文本
            top_k: 返回top-k个结果
            metadata_filter: 元数据过滤条件
            
        Returns:
            检索结果字典
        """
        start_time = time.time()
        
        try:
            # 1. 向量化查询文本
            app_logger.info(f"开始向量化查询文本: {query[:50]}...")
            query_vector = embedding_model.encode(query)
            
            if query_vector.size == 0:
                raise ValueError("查询向量生成失败")
            
            # 2. 向量搜索
            app_logger.info(f"开始向量搜索，top_k={top_k}")
            search_results = vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
                metadata_filter=metadata_filter
            )
            
            # 3. 转换为RetrievalResult对象
            results = [
                RetrievalResult(
                    chunk_id=result["chunk_id"],
                    text=result["text"],
                    score=result["score"],
                    metadata=result.get("metadata")
                )
                for result in search_results
            ]
            
            response_time = time.time() - start_time
            
            # 4. 异步记录日志
            log_id = await retrieval_logger.log_retrieval(
                query=query,
                top_k=top_k,
                results=results,
                response_time=response_time,
                metadata=metadata_filter
            )
            
            app_logger.info(f"检索完成，返回 {len(results)} 个结果，耗时 {response_time:.2f}秒，log_id: {log_id}")
            
            return {
                "success": True,
                "message": f"检索成功，返回 {len(results)} 个结果",
                "query": query,
                "results": results,
                "total_results": len(results),
                "retrieval_time": response_time,
                "log_id": log_id
            }
            
        except Exception as e:
            response_time = time.time() - start_time
            error_msg = f"检索失败: {str(e)}"
            app_logger.error(error_msg, exc_info=True)
            
            return {
                "success": False,
                "message": error_msg,
                "query": query,
                "results": [],
                "total_results": 0,
                "retrieval_time": response_time,
                "log_id": None
            }


# 全局检索服务实例
retrieval_service = RetrievalService()


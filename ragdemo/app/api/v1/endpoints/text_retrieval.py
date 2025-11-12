"""
文本检索API端点
"""
from fastapi import APIRouter, HTTPException, status
from app.models.schemas import TextRetrievalRequest, TextRetrievalResponse
from app.services.retrieval_service import retrieval_service
from app.core.logging_config import app_logger

router = APIRouter()


@router.post(
    "/retrieve",
    response_model=TextRetrievalResponse,
    summary="文本检索接口",
    description="接收查询文本，在向量数据库中进行相似性搜索，并异步记录检索日志"
)
async def retrieve_text(request: TextRetrievalRequest):
    """
    文本检索接口
    
    - **query**: 查询文本
    - **top_k**: 返回最相关的top-k个结果（默认5，最大20）
    - **metadata_filter**: 可选的元数据过滤条件
    
    返回检索结果，包括：
    - 最相关的文本块列表
    - 相似度分数
    - 检索时间
    - 日志ID（用于追踪检索记录）
    """
    try:
        app_logger.info(f"收到文本检索请求，查询: {request.query[:50]}...")
        
        # 调用检索服务
        result = await retrieval_service.retrieve(
            query=request.query,
            top_k=request.top_k,
            metadata_filter=request.metadata_filter
        )
        
        # 转换为响应模型
        response = TextRetrievalResponse(
            success=result["success"],
            message=result["message"],
            query=result["query"],
            results=result["results"],
            total_results=result["total_results"],
            retrieval_time=result["retrieval_time"],
            log_id=result["log_id"]
        )
        
        if not result["success"]:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result["message"]
            )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        app_logger.error(f"文本检索接口错误: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"文本检索失败: {str(e)}"
        )


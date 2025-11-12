"""
文本处理API端点
"""
from fastapi import APIRouter, HTTPException, status
from app.models.schemas import TextProcessRequest, TextProcessResponse, TextChunk
from app.services.text_processor import text_processor
from app.core.logging_config import app_logger

router = APIRouter()


@router.post(
    "/process",
    response_model=TextProcessResponse,
    summary="文本处理接口",
    description="接收文本输入，进行递归分块、向量化并存储到Milvus向量数据库"
)
async def process_text(request: TextProcessRequest):
    """
    文本处理接口
    
    - **text**: 待处理的文本内容
    - **metadata**: 可选的元数据信息
    
    返回处理结果，包括：
    - 生成的文本块列表
    - 存储状态
    - 处理时间
    """
    try:
        app_logger.info(f"收到文本处理请求，文本长度: {len(request.text)}")
        
        # 调用文本处理服务
        result = text_processor.process_text(
            text=request.text,
            metadata=request.metadata
        )
        
        # 转换为响应模型
        response = TextProcessResponse(
            success=result["success"],
            message=result["message"],
            total_chunks=result["total_chunks"],
            chunks=[
                TextChunk(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    start_index=chunk["start_index"],
                    end_index=chunk["end_index"],
                    metadata=chunk.get("metadata")
                )
                for chunk in result["chunks"]
            ],
            stored_count=result["stored_count"],
            processing_time=result["processing_time"]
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
        app_logger.error(f"文本处理接口错误: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"文本处理失败: {str(e)}"
        )


"""
文本处理服务
"""
import time
from typing import List, Dict, Any
import numpy as np
from app.core.logging_config import app_logger
from app.utils.text_chunker import RecursiveTextChunker
from app.utils.embedding import embedding_model
from app.services.vector_store import vector_store


class TextProcessor:
    """文本处理服务"""
    
    def __init__(self):
        """初始化文本处理器"""
        self.chunker = RecursiveTextChunker()
    
    def process_text(
        self,
        text: str,
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        处理文本：分块、向量化、存储
        
        Args:
            text: 待处理的文本
            metadata: 可选的元数据
            
        Returns:
            处理结果字典
        """
        start_time = time.time()
        
        try:
            # 1. 文本分块
            app_logger.info("开始文本分块")
            chunks = self.chunker.chunk_text(text)
            
            if not chunks:
                return {
                    "success": False,
                    "message": "文本分块失败，未生成任何文本块",
                    "total_chunks": 0,
                    "chunks": [],
                    "stored_count": 0,
                    "processing_time": time.time() - start_time
                }
            
            # 2. 向量化
            app_logger.info(f"开始向量化 {len(chunks)} 个文本块")
            texts = [chunk["text"] for chunk in chunks]
            vectors = embedding_model.encode(texts)
            
            if len(vectors) != len(chunks):
                raise ValueError(f"向量数量({len(vectors)})与文本块数量({len(chunks)})不匹配")
            
            # 3. 准备元数据
            chunk_metadata_list = []
            for chunk in chunks:
                chunk_meta = {
                    "start_index": chunk["start_index"],
                    "end_index": chunk["end_index"]
                }
                if metadata:
                    chunk_meta.update(metadata)
                chunk_metadata_list.append(chunk_meta)
            
            # 4. 存储到Milvus
            app_logger.info("开始存储向量到Milvus")
            chunk_ids = [chunk["chunk_id"] for chunk in chunks]
            stored_count = vector_store.insert(
                chunk_ids=chunk_ids,
                texts=texts,
                vectors=vectors,
                metadata_list=chunk_metadata_list
            )
            
            processing_time = time.time() - start_time
            
            app_logger.info(f"文本处理完成，共处理 {len(chunks)} 个文本块，存储 {stored_count} 条记录，耗时 {processing_time:.2f}秒")
            
            return {
                "success": True,
                "message": f"成功处理文本，生成 {len(chunks)} 个文本块",
                "total_chunks": len(chunks),
                "chunks": chunks,
                "stored_count": stored_count,
                "processing_time": processing_time
            }
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"文本处理失败: {str(e)}"
            app_logger.error(error_msg, exc_info=True)
            
            return {
                "success": False,
                "message": error_msg,
                "total_chunks": 0,
                "chunks": [],
                "stored_count": 0,
                "processing_time": processing_time
            }


# 全局文本处理器实例
text_processor = TextProcessor()


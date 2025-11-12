"""
异步日志记录工具
"""
import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
from app.core.config import settings
from app.core.logging_config import app_logger
from app.models.schemas import RetrievalLog, RetrievalResult


class AsyncRetrievalLogger:
    """异步检索日志记录器"""
    
    def __init__(self, log_file: str = None):
        """
        初始化日志记录器
        
        Args:
            log_file: 日志文件路径
        """
        # 使用相对路径（相对于项目根目录）
        log_file_path = log_file or settings.LOG_FILE.replace('.log', '_retrieval.jsonl')
        
        self.log_file = log_file_path
        self.log_dir = Path(self.log_file).parent
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._queue = asyncio.Queue()
        self._running = False
    
    async def _write_log(self, log_data: Dict[str, Any]):
        """写入日志到文件"""
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_data, ensure_ascii=False) + '\n')
        except Exception as e:
            app_logger.error(f"写入检索日志失败: {str(e)}")
    
    async def _log_worker(self):
        """日志写入工作协程"""
        while self._running:
            try:
                log_data = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                await self._write_log(log_data)
                self._queue.task_done()
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                app_logger.error(f"日志工作协程错误: {str(e)}")
    
    async def start(self):
        """启动日志记录器"""
        if not self._running:
            self._running = True
            asyncio.create_task(self._log_worker())
            app_logger.info("异步检索日志记录器已启动")
    
    async def stop(self):
        """停止日志记录器"""
        self._running = False
        # 等待队列中的日志全部写入
        await self._queue.join()
        app_logger.info("异步检索日志记录器已停止")
    
    async def log_retrieval(
        self,
        query: str,
        top_k: int,
        results: List[RetrievalResult],
        response_time: float,
        metadata: Dict[str, Any] = None
    ) -> str:
        """
        异步记录检索日志
        
        Args:
            query: 查询文本
            top_k: 返回的top-k数量
            results: 检索结果列表
            response_time: 响应时间（秒）
            metadata: 可选的元数据
            
        Returns:
            日志ID
        """
        log_id = str(uuid.uuid4())
        
        log_data = {
            "log_id": log_id,
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "top_k": top_k,
            "results": [
                {
                    "chunk_id": r.chunk_id,
                    "text": r.text,
                    "score": float(r.score),
                    "metadata": r.metadata
                }
                for r in results
            ],
            "response_time": response_time,
            "metadata": metadata or {}
        }
        
        # 添加到队列异步写入
        await self._queue.put(log_data)
        
        app_logger.debug(f"检索日志已添加到队列，log_id: {log_id}")
        return log_id


# 全局日志记录器实例
retrieval_logger = AsyncRetrievalLogger()


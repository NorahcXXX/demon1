"""
文本分块工具模块 - 实现递归分块
"""
import re
from typing import List, Dict, Any
from app.core.config import settings
from app.core.logging_config import app_logger


class RecursiveTextChunker:
    """递归文本分块器"""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        """
        初始化分块器
        
        Args:
            chunk_size: 文本块大小（字符数）
            chunk_overlap: 文本块重叠大小（字符数）
            separators: 分隔符列表，按优先级排序
        """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        
        # 默认分隔符：按优先级排序（从大到小）
        if separators is None:
            self.separators = [
                "\n\n",  # 段落分隔
                "\n",    # 行分隔
                "。",    # 中文句号
                "！",    # 中文感叹号
                "？",    # 中文问号
                ". ",    # 英文句号+空格
                "! ",    # 英文感叹号+空格
                "? ",    # 英文问号+空格
                "；",    # 中文分号
                "; ",    # 英文分号+空格
                "，",    # 中文逗号
                ", ",    # 英文逗号+空格
                " ",     # 空格
                ""       # 字符级别
            ]
        else:
            self.separators = separators
    
    def _split_text(self, text: str, separator: str) -> List[str]:
        """使用指定分隔符分割文本"""
        if separator == "":
            # 字符级别分割
            return list(text)
        else:
            # 使用正则表达式分割，保留分隔符
            parts = re.split(f"({re.escape(separator)})", text)
            # 合并分隔符和内容
            result = []
            for i in range(0, len(parts) - 1, 2):
                if i + 1 < len(parts):
                    result.append(parts[i] + parts[i + 1])
                else:
                    result.append(parts[i])
            if len(parts) % 2 == 1:
                result.append(parts[-1])
            return [part for part in result if part]
    
    def _merge_splits(self, splits: List[str]) -> List[str]:
        """合并分割后的文本片段"""
        if not splits:
            return []
        
        chunks = []
        current_chunk = ""
        current_length = 0
        
        for split in splits:
            split_length = len(split)
            
            # 如果单个片段就超过chunk_size，需要强制分割
            if split_length > self.chunk_size:
                # 先保存当前chunk
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                    current_length = 0
                
                # 强制分割超长片段
                while len(split) > self.chunk_size:
                    chunks.append(split[:self.chunk_size].strip())
                    split = split[self.chunk_size:]
                
                current_chunk = split
                current_length = len(split)
            elif current_length + split_length <= self.chunk_size:
                # 可以添加到当前chunk
                current_chunk += split
                current_length += split_length
            else:
                # 当前chunk已满，保存并开始新chunk
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # 处理重叠
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + split
                    current_length = len(current_chunk)
                else:
                    current_chunk = split
                    current_length = split_length
        
        # 添加最后一个chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return [chunk for chunk in chunks if chunk]
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """
        递归分块文本
        
        Args:
            text: 待分块的文本
            
        Returns:
            文本块列表，每个块包含text、start_index、end_index
        """
        if not text or not text.strip():
            app_logger.warning("输入文本为空")
            return []
        
        # 递归分割
        splits = [text]
        for separator in self.separators:
            if len(splits) == 1 and len(splits[0]) <= self.chunk_size:
                # 如果已经足够小，不需要继续分割
                break
            
            new_splits = []
            for split in splits:
                if len(split) <= self.chunk_size:
                    new_splits.append(split)
                else:
                    new_splits.extend(self._split_text(split, separator))
            splits = new_splits
            
            # 如果所有片段都小于chunk_size，停止分割
            if all(len(s) <= self.chunk_size for s in splits):
                break
        
        # 合并片段
        chunks = self._merge_splits(splits)
        
        # 构建结果，包含索引信息
        result = []
        current_index = 0
        for i, chunk in enumerate(chunks):
            start_index = text.find(chunk, current_index)
            if start_index == -1:
                start_index = current_index
            end_index = start_index + len(chunk)
            current_index = end_index
            
            result.append({
                "chunk_id": f"chunk_{i}_{start_index}_{end_index}",
                "text": chunk,
                "start_index": start_index,
                "end_index": end_index
            })
        
        app_logger.info(f"文本分块完成，共生成 {len(result)} 个文本块")
        return result


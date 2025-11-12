"""
向量化工具模块 - 使用bge-m3进行文本向量化
"""
from typing import List, Union
import numpy as np
from FlagEmbedding import BGEM3FlagModel
from app.core.config import settings
from app.core.logging_config import app_logger


class EmbeddingModel:
    """BGE-M3向量化模型封装"""
    
    _instance = None
    _model = None
    
    def __new__(cls):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super(EmbeddingModel, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        """初始化模型"""
        if self._model is None:
            try:
                # 使用相对路径（相对于项目根目录）
                model_path = settings.BGE_M3_MODEL_PATH
                
                app_logger.info(f"正在加载BGE-M3模型: {model_path}")
                self._model = BGEM3FlagModel(
                    model_path,
                    use_fp16=True  # 使用fp16加速
                )
                app_logger.info("BGE-M3模型加载成功")
            except Exception as e:
                app_logger.error(f"BGE-M3模型加载失败: {str(e)}")
                raise
    
    @property
    def model(self):
        """获取模型实例"""
        if self._model is None:
            self.__init__()
        return self._model
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 12,
        max_length: int = None
    ) -> np.ndarray:
        """
        对文本进行向量化
        
        Args:
            texts: 单个文本或文本列表
            batch_size: 批处理大小
            max_length: 最大长度，默认使用配置中的值
            
        Returns:
            向量数组，shape为(n, 1024)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        if not texts:
            app_logger.warning("输入文本列表为空")
            return np.array([])
        
        try:
            max_length = max_length or settings.MAX_CHUNK_LENGTH
            app_logger.debug(f"开始向量化 {len(texts)} 个文本，batch_size={batch_size}, max_length={max_length}")
            
            # 使用bge-m3进行向量化，只返回dense向量
            result = self.model.encode(
                texts,
                batch_size=batch_size,
                max_length=max_length
            )
            
            # 提取dense向量
            if isinstance(result, dict):
                embeddings = result.get('dense_vecs', result)
            else:
                embeddings = result
            
            # 转换为numpy数组
            if not isinstance(embeddings, np.ndarray):
                embeddings = np.array(embeddings)
            
            # 确保是2维数组
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            
            app_logger.debug(f"向量化完成，形状: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            app_logger.error(f"向量化失败: {str(e)}")
            raise


# 全局模型实例
embedding_model = EmbeddingModel()


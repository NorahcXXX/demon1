"""
向量存储服务 - Milvus集成
"""
from typing import List, Dict, Any, Optional
import numpy as np
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility
)
from app.core.config import settings
from app.core.logging_config import app_logger


class MilvusVectorStore:
    """Milvus向量数据库服务"""
    
    _instance = None
    _collection = None
    _connected = False
    
    def __new__(cls):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super(MilvusVectorStore, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        """初始化Milvus连接"""
        if not self._connected:
            self._connect()
            self._setup_collection()
    
    def _connect(self):
        """连接Milvus"""
        try:
            connections.connect(
                alias="default",
                host=settings.MILVUS_HOST,
                port=settings.MILVUS_PORT
            )
            self._connected = True
            app_logger.info(f"成功连接到Milvus: {settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
        except Exception as e:
            app_logger.error(f"连接Milvus失败: {str(e)}")
            raise
    
    def _setup_collection(self):
        """设置或获取集合"""
        try:
            # 检查集合是否存在
            if utility.has_collection(settings.MILVUS_COLLECTION_NAME):
                self._collection = Collection(settings.MILVUS_COLLECTION_NAME)
                app_logger.info(f"集合 '{settings.MILVUS_COLLECTION_NAME}' 已存在")
            else:
                # 创建新集合
                fields = [
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                    FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=500),
                    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=settings.MILVUS_DIMENSION),
                    FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535)
                ]
                
                schema = CollectionSchema(
                    fields=fields,
                    description="文本向量存储集合"
                )
                
                self._collection = Collection(
                    name=settings.MILVUS_COLLECTION_NAME,
                    schema=schema
                )
                
                # 创建索引
                index_params = {
                    "metric_type": "L2",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 1024}
                }
                self._collection.create_index(
                    field_name="vector",
                    index_params=index_params
                )
                
                app_logger.info(f"集合 '{settings.MILVUS_COLLECTION_NAME}' 创建成功")
            
            # 加载集合到内存
            self._collection.load()
            app_logger.info("集合已加载到内存")
            
        except Exception as e:
            app_logger.error(f"设置集合失败: {str(e)}")
            raise
    
    @property
    def collection(self) -> Collection:
        """获取集合实例"""
        if self._collection is None:
            self._setup_collection()
        return self._collection
    
    def insert(
        self,
        chunk_ids: List[str],
        texts: List[str],
        vectors: np.ndarray,
        metadata_list: List[Dict[str, Any]] = None
    ) -> int:
        """
        插入向量数据
        
        Args:
            chunk_ids: 文本块ID列表
            texts: 文本列表
            vectors: 向量数组
            metadata_list: 元数据列表
            
        Returns:
            成功插入的数量
        """
        try:
            if len(chunk_ids) != len(texts) or len(texts) != len(vectors):
                raise ValueError("chunk_ids、texts和vectors的长度必须一致")
            
            # 准备数据
            import json
            metadata_strs = []
            if metadata_list:
                for meta in metadata_list:
                    metadata_strs.append(json.dumps(meta, ensure_ascii=False))
            else:
                metadata_strs = [json.dumps({})] * len(chunk_ids)
            
            # 转换向量为列表
            vector_list = vectors.tolist()
            
            # 插入数据
            data = [
                chunk_ids,
                texts,
                vector_list,
                metadata_strs
            ]
            
            self.collection.insert(data)
            self.collection.flush()
            
            app_logger.info(f"成功插入 {len(chunk_ids)} 条向量数据")
            return len(chunk_ids)
            
        except Exception as e:
            app_logger.error(f"插入向量数据失败: {str(e)}")
            raise
    
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        向量相似性搜索
        
        Args:
            query_vector: 查询向量
            top_k: 返回top-k个结果
            metadata_filter: 元数据过滤条件（暂不支持复杂过滤）
            
        Returns:
            搜索结果列表，每个结果包含chunk_id、text、score、metadata
        """
        try:
            # 确保查询向量是2维数组
            if query_vector.ndim == 1:
                query_vector = query_vector.reshape(1, -1)
            
            # 构建搜索参数
            search_params = {
                "metric_type": "L2",
                "params": {"nprobe": 10}
            }
            
            # 执行搜索
            results = self.collection.search(
                data=query_vector.tolist(),
                anns_field="vector",
                param=search_params,
                limit=top_k,
                output_fields=["chunk_id", "text", "metadata"]
            )
            
            # 处理搜索结果
            search_results = []
            import json
            
            for hits in results:
                for hit in hits:
                    # 解析metadata
                    metadata = {}
                    if hit.entity.get("metadata"):
                        try:
                            metadata = json.loads(hit.entity.get("metadata"))
                        except:
                            metadata = {}
                    
                    search_results.append({
                        "chunk_id": hit.entity.get("chunk_id"),
                        "text": hit.entity.get("text"),
                        "score": float(hit.score),
                        "metadata": metadata
                    })
            
            app_logger.info(f"搜索完成，返回 {len(search_results)} 个结果")
            return search_results
            
        except Exception as e:
            app_logger.error(f"向量搜索失败: {str(e)}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        try:
            stats = self.collection.num_entities
            return {
                "collection_name": settings.MILVUS_COLLECTION_NAME,
                "total_entities": stats
            }
        except Exception as e:
            app_logger.error(f"获取集合统计信息失败: {str(e)}")
            return {}


# 全局向量存储实例
vector_store = MilvusVectorStore()


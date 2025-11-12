"""
日志配置模块
"""
import logging
import sys
from pathlib import Path
from app.core.config import settings


def setup_logging():
    """配置应用日志"""
    # 使用相对路径（相对于项目根目录）
    log_file_path = Path(settings.LOG_FILE)
    log_dir = log_file_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 配置日志格式
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    
    # 配置根日志记录器
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper()),
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.FileHandler(str(log_file_path), encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # 获取应用日志记录器
    logger = logging.getLogger("app")
    return logger


# 创建应用日志记录器
app_logger = setup_logging()


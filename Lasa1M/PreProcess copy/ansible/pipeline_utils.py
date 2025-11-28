import os
import logging


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def sorted_frames(video_dir: str):
    frames = [f for f in os.listdir(video_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    frames.sort()
    return frames


def load_gray(path: str):
    # 延迟导入，避免在不需要时强制要求安装 opencv-python
    import cv2  # type: ignore
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def get_logger(name: str = "pipeline", level: int = logging.INFO) -> logging.Logger:
    """返回一个带对齐上下文字段的 logger；首次调用时装配自定义格式化器。
    输出格式：
      time | LEVEL | pid=xxxxx | gpu=G | obj=ID | stage=NAME | logger | message
    未提供的上下文字段将以 '-' 占位，避免 KeyError 与格式错乱。
    """

    class ContextFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            # 确保上下文字段存在
            for key in ("gpu", "obj", "stage"):
                if not hasattr(record, key):
                    setattr(record, key, "-")
            return super().format(record)

    root = logging.getLogger()
    if not root.handlers:
        root.setLevel(level)
        fmt = ContextFormatter(
            fmt="%(asctime)s | %(levelname)-5s | pid=%(process)5d | gpu=%(gpu)s | obj=%(obj)s | stage=%(stage)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        h = logging.StreamHandler()
        h.setLevel(level)
        h.setFormatter(fmt)
        root.addHandler(h)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger



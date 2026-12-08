"""画面采集抽象与驱动实现。"""

from .base import CaptureStatus, CapturedImage, ScreenCapture
from .mock_cap import MockCapture
from .opencv_cap import OpenCVCapture

__all__ = [
    "CaptureStatus",
    "CapturedImage",
    "MockCapture",
    "OpenCVCapture",
    "ScreenCapture",
]

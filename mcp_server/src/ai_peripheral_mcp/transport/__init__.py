"""HID 传输层抽象与驱动实现。"""

from .base import (
    PRESS_STATE_COMMANDS,
    RELEASE_ALL_UNCONFIRMED_HINT,
    SCREENSHOT_CONFIRM_HINT,
    FaultInjector,
    HidTransport,
    TransportStatus,
)
from .mock_tx import MockTransport
from .serial_tx import SerialPortLike, SerialTransport

__all__ = [
    "FaultInjector",
    "HidTransport",
    "MockTransport",
    "PRESS_STATE_COMMANDS",
    "RELEASE_ALL_UNCONFIRMED_HINT",
    "SCREENSHOT_CONFIRM_HINT",
    "SerialPortLike",
    "SerialTransport",
    "TransportStatus",
]

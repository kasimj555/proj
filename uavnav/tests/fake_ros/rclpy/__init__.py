"""Заглушка rclpy для оффлайн-теста нод (tests/sim_ros_harness.py). Не для реальной работы."""
from types import SimpleNamespace
CLOCK_NS = [1_000_000_000]
def init(args=None): pass
def ok(): return True
def shutdown(): pass
def spin(node): raise RuntimeError("fake rclpy: spin не поддерживается")
class _P:
    Type = SimpleNamespace(BOOL=0, DOUBLE=1)
    def __init__(self, *a, **k): pass
parameter = SimpleNamespace(Parameter=_P)
Parameter = _P

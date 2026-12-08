import numpy as np

from .base import GlobalPlanner


class StraightLinePlanner(GlobalPlanner):
    """Без глобальной карты: путь = прямая на цель (чисто реактивный режим)."""

    def plan(self, start, goal):
        return np.array([start, goal], dtype=float)

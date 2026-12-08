from types import SimpleNamespace
class PoseStamped:
    def __init__(self):
        self.header = SimpleNamespace(frame_id="", stamp=None)
        self.pose = SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                                    orientation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0))
class TransformStamped(PoseStamped): pass

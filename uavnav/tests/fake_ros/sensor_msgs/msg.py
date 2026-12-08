from types import SimpleNamespace
class PointField:
    def __init__(self, name, offset): self.name, self.offset = name, offset
class PointCloud2:
    def __init__(self): self.header = SimpleNamespace(frame_id="camera_link")
class Image:
    def __init__(self): self.header = SimpleNamespace(stamp=None, frame_id="")

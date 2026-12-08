from types import SimpleNamespace
ReliabilityPolicy = SimpleNamespace(BEST_EFFORT=0, RELIABLE=1)
DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL=0, VOLATILE=1)
HistoryPolicy = SimpleNamespace(KEEP_LAST=0)
class QoSProfile:
    def __init__(self, **kw): self.__dict__.update(kw)
qos_profile_sensor_data = QoSProfile()

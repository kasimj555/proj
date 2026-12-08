from types import SimpleNamespace
import rclpy

class _Time:
    def __init__(self, ns): self.nanoseconds = ns
    def to_msg(self): return SimpleNamespace(sec=self.nanoseconds // 10**9, nanosec=self.nanoseconds % 10**9)

class _Clock:
    def now(self): return _Time(rclpy.CLOCK_NS[0])

class _Logger:
    def __init__(self, name): self.name = name; self.lines = []
    def _p(self, lvl, msg, **kw):
        self.lines.append(f"[{lvl}] {msg}")
        print(f"[{lvl}] [{self.name}] {msg}", flush=True)
    def info(self, m, **kw): self._p("INFO", m)
    def warn(self, m, **kw): self._p("WARN", m)
    warning = warn
    def error(self, m, **kw): self._p("ERROR", m)

class _Pub:
    def __init__(self, topic): self.topic = topic; self.msgs = []
    def publish(self, m): self.msgs.append(m)

class Node:
    def __init__(self, name, parameter_overrides=None, **kw):
        self.subs, self.pubs, self.timers = {}, {}, []
        self._logger = _Logger(name)
    def create_publisher(self, typ, topic, qos):
        p = _Pub(topic); self.pubs[topic] = p; return p
    def create_subscription(self, typ, topic, cb, qos):
        self.subs[topic] = cb
    def create_timer(self, period, cb):
        self.timers.append((period, cb)); return SimpleNamespace(cancel=lambda: None)
    def get_clock(self): return _Clock()
    def get_logger(self): return self._logger
    def destroy_node(self): pass

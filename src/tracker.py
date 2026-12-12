"""Short-term ID tracking. Detections must contain center and bbox."""
from collections import deque
from dataclasses import dataclass, field
from math import hypot, isfinite


@dataclass
class Track:
    id: int
    center: tuple
    bbox: tuple
    last_seen: float
    velocity: tuple = (0.0, 0.0)
    hits: int = 1
    missed: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=90))

    def __post_init__(self):
        self.history.append((self.last_seen, *self.center))

    def predict(self, now):
        dt = now - self.last_seen
        return tuple(p + v * dt for p, v in zip(self.center, self.velocity))

    def observe(self, detection, now):
        center = detection["center"]
        dt = now - self.last_seen
        measured = [(a-b)/dt for a, b in zip(center, self.center)]
        weight = 1.0 if self.hits == 1 else 0.6
        self.velocity = tuple(weight*v + (1-weight)*old
                              for v, old in zip(measured, self.velocity))
        self.center = center
        self.bbox = detection["bbox"]
        self.last_seen = now
        self.hits += 1
        self.missed = 0
        self.history.append((now, *center))


class MultiObjectTracker:
    """One-to-one prediction matching, tuned for a single conveyor view."""

    def __init__(self, axis="x", max_gap=0.35, confirm=2):
        if axis not in ("x", "y"):
            raise ValueError("axis must be x or y")
        self.axis = axis
        self.max_gap = max_gap
        self.confirm = confirm
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 1
        self.last_time = None

    def update(self, detections, now):
        """Return only confirmed tracks observed on this frame. Use seconds."""
        if not isfinite(now) or (self.last_time is not None and now <= self.last_time):
            raise ValueError("Timestamps must increase. Reset before replay.")
        self.last_time = now
        self.tracks = {k: t for k, t in self.tracks.items()
                       if now - t.last_seen <= self.max_gap}
        pairs = []
        for key, t in self.tracks.items():
            px, py = t.predict(now)
            dt = now - t.last_seen
            x1, y1, x2, y2 = t.bbox
            for j, d in enumerate(detections):
                x, y = d["center"]
                a, b, c, e = d["bbox"]
                # Prefer the same lane. The perspective video has more lateral drift.
                if self.axis == "x":
                    if abs(y-t.center[1]) > 20:
                        continue
                    cost = hypot(x-px, 2*(y-py))
                    limit = 13 + 560*dt
                else:
                    cost = hypot(x-px, y-py)
                    limit = 40 + 950*dt
                if cost <= limit:
                    size_change = abs(c-a-(x2-x1)) + abs(e-b-(y2-y1))
                    pairs.append((cost + 0.12*size_change, key, j))

        used_tracks, used_detections = set(), set()
        for _, key, j in sorted(pairs):
            if key in used_tracks or j in used_detections:
                continue
            self.tracks[key].observe(detections[j], now)
            used_tracks.add(key)
            used_detections.add(j)

        for key, t in self.tracks.items():
            if key not in used_tracks:
                t.missed += 1
        for j, d in enumerate(detections):
            if j not in used_detections:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(key, d["center"], d["bbox"], now)

        return [t for t in self.tracks.values()
                if t.hits >= self.confirm and t.missed == 0]
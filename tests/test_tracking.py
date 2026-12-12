"""From the task1 root: python -m unittest discover -s tests -p test_tracking.py -v"""
import random
import unittest
from src.tracker import MultiObjectTracker
from src.simulator import ConveyorSimulator
from src.detector import ObjectDetector


def detection(x, y=220):
    return dict(center=(x,y), bbox=(x-25,y-25,x+25,y+25))


class TrackingTests(unittest.TestCase):
    def test_order_and_crossing(self):
        tracker = MultiObjectTracker()
        for i in range(15):
            ds = [detection(100 + 10*i), detection(245 - 10*i)]
            if i % 2:
                ds.reverse()
            visible = tracker.update(ds, i/30)
            if i:
                self.assertEqual([t.center[0] for t in visible], [100+10*i, 245-10*i])

    def test_dropout(self):
        tracker = MultiObjectTracker()
        tracker.update([detection(100)], 0)
        tracker.update([detection(105)], 1/30)
        for i in range(2, 7):
            self.assertEqual(tracker.update([], i/30), [])
        track, = tracker.update([detection(135)], 7/30)
        self.assertEqual(track.id, 1)
        self.assertEqual(len(track.history), 3)

    def test_timeout_and_reset(self):
        tracker = MultiObjectTracker(confirm=1)
        tracker.update([detection(100)], 0)
        self.assertEqual(tracker.update([detection(100)], .6)[0].id, 2)
        tracker.reset()
        self.assertEqual(tracker.update([detection(100)], 0)[0].id, 1)

    def test_single_detection_used_once(self):
        tracker = MultiObjectTracker(confirm=1)
        tracker.update([detection(100), detection(120)], 0)
        self.assertEqual(len(tracker.update([detection(110)], .04)), 1)

    def test_time(self):
        tracker = MultiObjectTracker()
        tracker.update([], 0)
        with self.assertRaises(ValueError):
            tracker.update([], 0)

    def test_touching_stop_restart_slip_and_light(self):
        random.seed(8)
        sim = ConveyorSimulator()
        sim.objects.clear()
        sim.next_spawn_distance = 10000
        sim.add_object(x=100, y=230, radius=30)
        sim.add_object(x=100, y=290, radius=30)
        sim.add_object(x=460, y=380, radius=25, speed_factor=.6)
        detector = ObjectDetector()
        tracker = MultiObjectTracker()
        identities = {}
        for i in range(100):
            if i in (20,45):
                sim.toggle_running()
            if i in (10,30,50,80):
                sim.change_lighting()
            if i == 60:
                sim.increase_speed()
            sim.update(1/30)
            ds, _ = detector.detect(sim.generate_frame())
            visible = tracker.update(ds, i/30)
            if i == 0:
                continue
            # The simulator's reference positions are used only to check output.
            self.assertEqual(len(visible), 3)
            for obj in sim.objects:
                t = min(visible, key=lambda item: abs(item.center[1]-obj['y']))
                self.assertLessEqual(abs(t.center[0]-obj['x']), 3)
                self.assertLessEqual(abs(t.center[1]-obj['y']), 3)
                self.assertEqual(identities.setdefault(obj['id'], t.id), t.id)
        self.assertEqual(len(set(identities.values())), 3)


if __name__ == '__main__':
    unittest.main()
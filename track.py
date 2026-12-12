"""Run Phase 8 on the simulator or the supplied portrait conveyor clip."""
import argparse
import csv
import math
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from src.detector import ObjectDetector
from src.parcels import parcels
from src.simulator import ConveyorSimulator
from src.tracker import MultiObjectTracker


def draw(frame, tracks, video, timestamp, held):
    img = frame.copy()
    h, w = img.shape[:2]
    top, bottom = (410, 710) if video else (160, 440)
    for y in (top, bottom):
        cv.line(img, (150 if video else 0, y), (w-1, y), (205, 178, 89), 1)
    colors = [(103, 255, 167), (58, 198, 255), (255, 200, 100), (254, 155, 238)]
    for t in tracks:
        color = colors[(t.id-1) % len(colors)]
        points = np.array([(x, y) for _, x, y in list(t.history)[-25:]], np.int32)
        cv.polylines(img, [points], False, color, 2, cv.LINE_AA)
        a, b, c, d = t.bbox
        cv.rectangle(img, (a, b), (c, d), color, 2)
        cv.circle(img, t.center, 4, (16, 20, 20), -1)
        cv.circle(img, t.center, 3, color, -1)
        x = min(a, w-78)
        cv.rectangle(img, (x, b-24), (x+76, b), color, -1)
        cv.putText(img, f'ID {t.id:02d}', (x+6, b-6), 0, .5, (22, 23, 25), 2, cv.LINE_AA)
    cv.rectangle(img, (0, 0), (w, 74), (31, 27, 23), -1)
    cv.putText(img, 'LINEWATCH  /  TRACKING', (13, 28), 0, .62, (148, 245, 183), 2, cv.LINE_AA)
    cv.putText(img, f'{timestamp:05.2f}s   Visible {len(tracks)}   Held {held}',
               (13, 58), 0, .55, (238, 238, 238), 1, cv.LINE_AA)
    if not video:
        cv.putText(img, 'SPACE stop/resume   T touching   S slip   A add   L light   +/- speed   R reset   Q exit',
                   (17, 563), 0, .55, (235, 235, 235), 1, cv.LINE_AA)
    return img


def run(args):
    video = bool(args.video)
    capture = cv.VideoCapture(args.video) if video else None
    writer = log = None
    ids = set()
    frame_no = segment = 0
    try:
        if video:
            if not capture.isOpened():
                raise ValueError(f'Could not open {args.video}')
            fps = capture.get(cv.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError('Video needs a valid constant frame rate.')
            tracker = MultiObjectTracker(axis='y', max_gap=.20, confirm=3)
        else:
            fps = 30.0
            sim = ConveyorSimulator()
            detector = ObjectDetector()
            tracker = MultiObjectTracker()
        if args.save:
            root = Path('outputs')
            root.mkdir(exist_ok=True)
            base = root / ('tracks_video' if video else 'tracks_sim')
            log = base.with_suffix('.csv').open('w', newline='', encoding='utf-8')
            rows = csv.writer(log)
            rows.writerow(['segment','frame','seconds','id','cx','cy','x1','y1','x2','y2'])
        print('Q or Esc quits. Visible = confirmed observations. Held = temporarily missing.')
        while not args.frames or frame_no < args.frames:
            start = time.perf_counter()
            timestamp = frame_no / fps
            if video:
                ok, frame = capture.read()
                if not ok:
                    break
                detections = parcels(frame)
            else:
                # Fixed simulation steps keep timing consistent with exported video.
                if frame_no:
                    sim.update(1/fps)
                frame = sim.generate_frame()
                detections, _ = detector.detect(frame)
            tracks = tracker.update(detections, timestamp)
            held = sum(t.missed > 0 and t.hits >= tracker.confirm
                       for t in tracker.tracks.values())
            for t in tracks:
                ids.add((segment, t.id))
                if log:
                    rows.writerow([segment, frame_no, round(timestamp, 6), t.id,
                                   *t.center, *t.bbox])
            img = draw(frame, tracks, video, timestamp, held)
            if args.save:
                if writer is None:
                    writer = cv.VideoWriter(str(base.with_suffix('.mp4')),
                                            cv.VideoWriter_fourcc(*'mp4v'), fps,
                                            (img.shape[1], img.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError('MP4 writer failed. Try without --save.')
                writer.write(img)
            frame_no += 1
            if args.headless:
                continue
            cv.imshow('Phase 8 | Tracking', img)
            delay = max(1, round(1000*(1/fps - (time.perf_counter()-start))))
            key = cv.waitKey(delay) & 255
            if key in (27, 81, 113):
                break
            if video:
                continue
            action = {' ': sim.toggle_running, 'a': sim.add_object,
                      't': sim.add_touching_objects, 's': sim.add_slipping_object,
                      'l': sim.change_lighting, '+': sim.increase_speed,
                      '=': sim.increase_speed, '-': sim.decrease_speed}.get(chr(key).lower())
            if action:
                action()
            if key in (82, 114):
                sim.reset()
                tracker.reset()
                segment += 1
        print(f'Frames: {frame_no} | Confirmed IDs: {len(ids)} (includes partial entries)')
        if args.save:
            print(f'Saved {base}.mp4 and {base}.csv')
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if log is not None:
            log.close()
        if not args.headless:
            cv.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', help='Path to the original 396 x 848 conveyor.mp4')
    parser.add_argument('--save', action='store_true', help='Replace tracking CSV and MP4')
    parser.add_argument('--headless', action='store_true', help='Process without a window')
    parser.add_argument('--frames', type=int, default=0, help='Optional maximum frame count')
    args = parser.parse_args()
    if args.frames < 0 or (args.headless and not args.video and not args.frames):
        parser.error('Use a positive --frames value for a headless simulation.')
    run(args)
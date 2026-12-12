"""Measure upward passages in the supplied 396 x 848 conveyor clip.
Usage: python analyze.py videos/conveyor.mp4 [--show]
Requires numpy and opencv-python. All distances are image pixels.
"""
import argparse
import csv
from pathlib import Path
import cv2 as cv
import numpy as np


def foreground(frame):
    # Narrow belt section above the bright transfer bar.
    b, g, r = cv.split(frame[410:510, 175:365])
    edge = abs(cv.Sobel(g, cv.CV_16S, 1, 0))
    return ((cv.subtract(r, b) > 15) | (g > 155) | (g < 65) | (edge > 70))


def flow(old, new, mask):
    pts = cv.goodFeaturesToTrack(old, 80, 0.015, 6, mask=mask)
    if pts is None:
        return np.empty((0, 2))
    options = dict(winSize=(21, 21), maxLevel=3)
    nxt, ok, _ = cv.calcOpticalFlowPyrLK(old, new, pts, None, **options)
    back, valid, _ = cv.calcOpticalFlowPyrLK(new, old, nxt, None, **options)
    good = (ok & valid).ravel().astype(bool)
    good &= np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.5
    return (nxt - pts).reshape(-1, 2)[good]


def motion(old, new, prev_mask):
    # The left machine support provides a local reference for camera shake.
    fixed = np.zeros_like(old)
    fixed[400:730, 30:145] = 255
    ref = flow(old, new, fixed)
    if len(ref) < 4:
        return None, None
    shift = np.median(ref, axis=0)
    area = np.zeros_like(old)
    area[410:510, 175:365] = prev_mask.astype(np.uint8) * 255
    area[:435] = 0
    area[:, 340:] = 0
    d = flow(old, new, area) - shift
    dy = -d[:, 1]
    dy = dy[(dy > -3) & (dy < 35)]
    return (float(np.median(dy)) if len(dy) >= 3 else None), float(shift[1])


def seam(gray):
    # Track a narrow, bright transverse stitch across the near belt only.
    x = np.arange(225, 390)
    a = gray[np.arange(540, 835)[:, None] - np.rint((x-300)*.08).astype(int), x]
    a = a.astype(np.float32)
    contrast = a[12:-12] - np.maximum(a[:-24], a[24:])
    score = (contrast > 21).mean(axis=1)
    j = int(score.argmax())
    if score[j] < 0.72 or np.median(a[j+12]) > 190:
        return None
    near = np.arange(max(j-6, 0), min(len(score), j+7))
    return float(552 + np.average(near, weights=score[near]**2))


def run(path, show=False):
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    fps = cap.get(cv.CAP_PROP_FPS)
    if not fps > 0:
        raise ValueError("Source FPS missing")
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    writer = cv.VideoWriter(str(out/"review.mp4"), cv.VideoWriter_fourcc(*"mp4v"),
                            fps, (720, 848))
    if not writer.isOpened():
        raise RuntimeError("MP4 writer unavailable")
    events, rows, seam_steps = [], [], []
    old = prev_mask = prev_y = None
    active = None
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (848, 396):
                raise ValueError("This gate is calibrated for the 396 x 848 clip only.")
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            mask = foreground(frame)
            y = seam(gray)
            step = shake = None
            if old is not None:
                step, shake = motion(old, gray, prev_mask)
            if y is not None and prev_y is not None and shake is not None and abs(y-prev_y)<55:
                seam_steps = (seam_steps + [prev_y - y + shake])[-3:]
            else:
                seam_steps = []
            belt = None
            if len(seam_steps) >= 2:
                belt = round(abs(np.mean(seam_steps))*fps, 1)
            old, prev_mask, prev_y = gray, mask, y

            # Occupancy with short-gap tolerance, then upward motion confirmation.
            occupied = mask[60:70].mean() > .08
            if occupied:
                if active is None:
                    active = dict(first=i, hits=0, moves=[])
                active["last"] = i
                active["hits"] += 1
                if step is not None:
                    active["moves"].append(step)
            speed = None
            if active:
                moves = active["moves"]
                if len(moves) >= 3:
                    speed = round(float(np.mean(moves))*fps, 1)
                if i-active["last"] >= 3:
                    if active["hits"] >= 5 and speed is not None and sum(moves)>8:
                        events.append((len(events)+1, round(active["first"]/fps,3),
                                       round(active["last"]/fps,3), speed, len(moves)))
                    active = None
                    speed = None
            rows.append((i, round(i/fps,4), len(events), speed, belt,
                         None if y is None else round(y,1)))

            # All overlays are applied after measurement.
            panel = np.full((848,720,3), (28,24,20), np.uint8)
            panel[:,:396] = frame
            white, muted = (245,244,241), (187,175,161)
            mint, gold = (169,232,106), (97,203,255)
            def label(txt,x,y0,color=white,size=.52,thick=1):
                cv.putText(panel,txt,(x,y0),cv.FONT_HERSHEY_SIMPLEX,size,color,thick,cv.LINE_AA)
            cv.line(panel,(175,475),(365,475),gold if occupied else mint,2)
            label('GATE',115,481,mint,.44,2)
            if y is not None:
                cv.line(panel,(225,round(y+6)),(389,round(y-7)),gold,2)
            label('LINEWATCH',416,42,mint,.74,2)
            label(f'Camera 01   /   {i/fps:05.2f} s',416,73,muted)
            label('UPWARD PASSAGES',416,130,muted)
            label(str(len(events)).zfill(2),414,193,white,1.85,3)
            label('PARCEL AT GATE',416,246,muted)
            label(f'{speed:.0f} px/s' if speed is not None else '--',416,285,mint,.86,2)
            label('NEAR BELT SEAM',416,340,muted)
            label(f'{belt:.0f} px/s' if belt is not None else 'Unavailable',416,379,gold,.82,2)
            label('ID       Exit         px/s',416,440,muted)
            for j,(num,_,t,sp,_) in enumerate(events):
                label(f'{num:02d}      {t:05.2f} s       {sp:3.0f}',416,472+j*28,white,.49)
            label('Image speeds at different depths',411,789,muted,.47)
            label('No physical scale supplied',411,816,muted,.47)
            writer.write(panel)
            i += 1
            if show:
                cv.imshow("Conveyor | Q to quit", panel)
                if cv.waitKey(max(1,round(1000/fps))) & 255 in (27,113,81):
                    break
    finally:
        cap.release()
        writer.release()
        if show:
            cv.destroyAllWindows()
    for name,header,records in [
        ("crossings.csv","passage,start_s,last_occupied_s,mean_upward_px_s,flow_samples",events),
        ("measurements.csv","frame,time_s,confirmed_count,current_parcel_px_s,near_belt_px_s,seam_y_px",rows)
    ]:
        with (out/name).open("w",newline="",encoding="utf-8") as file:
            w = csv.writer(file)
            w.writerow(header.split(","))
            w.writerows(records)
    print(f"Processed {i} frames, {len(events)} upward passages. Files in {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default="videos/conveyor.mp4")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    run(args.video, args.show)

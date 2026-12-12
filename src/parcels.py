"""Detector for the near section of the supplied 396 x 848 parcel video."""
import cv2 as cv
import numpy as np


def parcels(frame):
    if frame.shape[:2] != (848, 396):
        raise ValueError("This parcel detector expects the 396 x 848 conveyor.mp4 view.")
    y0, x0 = 410, 150
    area = frame[y0:710, x0:]
    b, g, r = cv.split(area)
    y, x = np.indices(g.shape)
    # Exclude the rails. The belt widens toward the camera.
    belt = (x > 12 + .17*y) & (x < 185 + 1.3*y)
    contrast = abs(cv.Sobel(g, cv.CV_16S, 1, 0))
    mask = ((cv.subtract(r, b) > 16) | (g > 158) | (g < 60) | (contrast > 95))
    # Remove isolated horizontal reflections from the fixed transfer bar.
    mask &= belt
    # Suppress the thin horizontal transfer bar and belt seam.
    mask &= ~((g > 155) & (cv.erode(g, np.ones((17,1),'uint8')) < 130) & (cv.subtract(r,b)<14))
    rows = np.flatnonzero(mask.sum(axis=1) >= 9)
    dets = []
    for part in np.split(rows, np.flatnonzero(np.diff(rows)>19)+1):
        if len(part)<22 or part[-1]-part[0]<28:
            continue
        yy, xx = np.nonzero(mask[part])
        left, right = np.percentile(xx, [2,98])
        if right-left<35 or len(xx)<500:
            continue
        x1, x2 = int(left+x0), int(right+x0)
        y1, y2 = int(part[0]+y0), int(part[-1]+y0)
        # Reject shallow fragments at the top boundary where the rails flare.
        if y2 < 454:
            continue
        dets.append(dict(center=((x1+x2)//2, (y1+y2)//2), bbox=(x1,y1,x2,y2)))
    return dets
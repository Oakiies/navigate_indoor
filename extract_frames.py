"""Pull a few real-frame-numbered stills out of a rendered AR clip."""
import os
import sys

import cv2

path = sys.argv[1]
start = int(sys.argv[2])
step = int(sys.argv[3])
outdir = sys.argv[4]
targets = [int(a) for a in sys.argv[5:]]

os.makedirs(outdir, exist_ok=True)
cap = cv2.VideoCapture(path)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print('total', total)
for rf in targets:
    oi = round((rf - start) / step)
    if 0 <= oi < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, oi)
        ok, fr = cap.read()
        if ok:
            cv2.imwrite(f'{outdir}/real{rf}.jpg', fr)
            print('saved', rf)
cap.release()

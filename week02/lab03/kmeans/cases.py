"""Generate controlled color scenes and benchmark grayscale thresholds.
Run python cases.py in the notebook environment. Outputs are relative to this file.
"""
import os
from pathlib import Path
import json

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import cv2
import numpy as np
from sklearn.cluster import KMeans

root = Path(__file__).resolve().parent
images = root / 'images'
images.mkdir(exist_ok=True)


def write(name, image):
    assert cv2.imwrite(str(images / f'{name}.png'), image)


def scene():
    """Render a matte conveyor and three steel rings under one overhead light."""
    rng = np.random.default_rng(29)
    y, x = np.mgrid[:288, :512]
    normals = rng.normal(size=x.shape)
    brush = cv2.GaussianBlur(normals, (31, 1), 6) * 16
    belt = 235 + 2 * np.sin(y * 2) + 0.22 * brush + 1.5 * normals
    mask = np.zeros_like(x, dtype=bool)
    alloy = np.zeros_like(belt)
    for cx, cy, radius, hole, shade in [(99,149,74,34,95), (265,117,70,27,119), (420,165,63,25,84)]:
        dx, dy = x - cx, y - cy
        r = np.hypot(dx, dy)
        a = np.arctan2(dy, dx)
        ring = (r <= radius) & (r >= hole)
        mask |= ring
        face = shade + brush + 2 * normals + 14 * np.cos(2 * a + .55) + 3 * np.sin(2.8 * r)
        face += 13 * np.cos(a + 1)
        rim = np.exp(-((radius - r - 2) / 2.2)**2) - np.exp(-((r - hole - 2)/2.2)**2)
        face -= 39 * rim * np.cos(a - 1)
        alloy[ring] = face[ring]
    fg = alloy[:, :, None] * np.array([1.14, 1., .82])
    bg = belt[:, :, None] * np.array([.96, 1., 1.02])
    contact = cv2.GaussianBlur(mask.astype(float), (29, 29), 5)
    bg -= 38 * np.roll(contact, (3, 4), axis=(0, 1))[:, :, None]
    # Target is the geometric object before optical blur and sensor noise.
    clean = cv2.GaussianBlur(np.where(mask[:, :, None], fg, bg), (5, 5), .65)
    lights = [1., .75, .75 + .18 * (2 * x / 511 - 1),
              .43 + .57 / (1 + np.exp((x + .6 * y - 358) / 8))]
    for i, (lamp, grain) in enumerate(zip(lights, [1., 2., 6., 6.]), 1):
        signal = clean * np.asarray(lamp)[..., None] + grain * rng.normal(size=mask.shape)[..., None]
        write(f'case{i}', np.clip(np.rint(signal), 0, 255).astype('uint8'))
        write(f'ref{i}', np.uint8(mask) * 255)


def benchmark(i):
    bgr = cv2.imread(str(images / f'case{i}.png'))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ref = cv2.imread(str(images / f'ref{i}.png'), cv2.IMREAD_GRAYSCALE) > 0
    pixels = gray.reshape(-1, 1).astype('float32')
    model = KMeans(n_clusters=2, random_state=0, n_init=10).fit(pixels)
    centers = np.sort(model.cluster_centers_.ravel())
    T = int(centers.mean())
    _, fixed = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    write(f'case{i}_gray', gray)
    write(f'case{i}_fixed', fixed)
    modes = [cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV, cv2.THRESH_TRUNC,
             cv2.THRESH_TOZERO, cv2.THRESH_TOZERO_INV]
    for j, mode in enumerate(modes):
        _, out = cv2.threshold(gray, T, 255, mode)
        write(f'case{i}_{j}', out)
        if mode == cv2.THRESH_BINARY_INV:
            ml = out
    assert np.array_equal(ml > 0, gray <= T)
    def iou(pred):
        return np.count_nonzero((pred > 0) & ref) / np.count_nonzero((pred > 0) | ref)
    return dict(centers=centers.tolist(), T=T, fixed_iou=iou(fixed),
                ml_iou=iou(ml))


if __name__ == '__main__':
    scene()
    scores = [benchmark(i) for i in range(1, 5)]
    report = json.dumps(scores, indent=2)
    (root / 'results.json').write_text(report, encoding='utf8')
    print(report)

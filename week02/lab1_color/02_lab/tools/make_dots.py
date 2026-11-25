#!/usr/bin/env python3
"""สร้างภาพทดลองของขั้นที่ 16 และ 17 (เฉลยแน่นอนเพราะสคริปต์เป็นผู้วาดเอง)

  python tools/make_dots.py        # รันใน container ที่โฟลเดอร์ week02/lab1_color/02_lab

ขั้นที่ 16 · แผ่นจุดแบบ Ishihara (seed 0)
  data/plate.png          640 × 640 · จุดกลม 1,116 จุดบนพื้นสีครีม (213 จุดอยู่ในตัวเลข) · จุดที่อยู่ในตัวเลข "74" เป็นโทนส้มอมชมพู จุดที่เหลือเป็นโทนเขียวอมเหลือง
                          ความสว่าง L* ของจุดทั้ง 2 กลุ่มสุ่มจากช่วงเดียวกัน (40–80) → ในภาพเทาตัวเลขหายไป
  data/plate_dots.png     หมายเลขจุดของทุกพิกเซล (16 บิต · 0 = พื้น)
  data/plate.json         ของแต่ละจุด: หมายเลข · จุดกลาง · รัศมี · figure (1 = อยู่ในตัวเลข)

ขั้นที่ 17 · ถาดลูกอม 3 ถาด (seed 1) ถาดละ 12 × 16 = 192 เม็ด · เม็ดปกติมี 2 เฉดที่ถูกต้อง (เขียวอ่อน และ เขียวเข้ม)
  data/tray_normal.png    เม็ดปกติล้วน ใช้เรียนการแจกแจงของสีปกติ
  data/tray_val.png       มีเม็ดผิดสี 12 เม็ด ใช้เลือกเกณฑ์ตัดสิน
  data/tray_test.png      มีเม็ดผิดสี 12 เม็ด (คนละตำแหน่ง) ใช้วัดผลครั้งสุดท้าย
  data/tray.json          ของแต่ละถาด: จุดกลาง · รัศมี · anomaly (0/1) · ชนิด
  เม็ดผิดสี 4 ชนิด: between (สีอยู่กึ่งกลางระหว่าง 2 เฉดปกติ) · yellowish (เขียวอ่อนที่อมเหลือง) · bluish (เขียวเข้มที่อมฟ้า) · brown (น้ำตาล เห็นชัด)
  ทุกถาดมีแสงไล่ระดับ (0.78–1.0) ทิศต่างกัน และ Gaussian noise sigma 3
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def lab_to_bgr(lab):
    """Lab (L 0–100) → B, G, R ช่วง 0–255"""
    px = np.float32(lab).reshape(1, 1, 3)
    return np.clip(cv2.cvtColor(px, cv2.COLOR_Lab2BGR)[0, 0] * 255, 0, 255)


# ------------------------------------------------------------------ ขั้นที่ 16
def make_plate():
    rng = np.random.default_rng(0)
    size = 640
    digit = np.zeros((size, size), np.uint8)                                         # ตัวเลข 74 วาดด้วยเส้นหนา 44 พิกเซล
    cv2.polylines(digit, [np.array([(105, 160), (285, 160), (185, 490)], np.int32)], False, 255, 44, cv2.LINE_AA)
    cv2.polylines(digit, [np.array([(475, 490), (475, 150), (335, 385), (555, 385)], np.int32)], False, 255, 44, cv2.LINE_AA)
    img = np.full((size, size, 3), (215, 232, 240), np.float32)                     # พื้นสีครีม
    ids = np.zeros((size, size), np.uint16)
    dots, tries = [], 0
    while tries < 80000 and len(dots) < 2500:                                        # วางจุดแบบสุ่มโดยไม่ให้ทับกัน
        tries += 1
        r = rng.uniform(4, 10)
        x, y = rng.uniform(r, size - r, 2)
        if np.hypot(x - size / 2, y - size / 2) > size / 2 - r - 4:
            continue
        if any(np.hypot(x - d["x"], y - d["y"]) < r + d["r"] + 1.5 for d in dots):
            continue
        figure = int(digit[int(y), int(x)] > 127)
        L = rng.uniform(40, 80)                                                      # ความสว่างสุ่มจากช่วงเดียวกันทั้ง 2 กลุ่ม
        ab = (rng.normal(24, 5), rng.normal(34, 6)) if figure else (rng.normal(-6, 5), rng.normal(40, 6))
        dots.append({"id": len(dots) + 1, "x": round(float(x), 1), "y": round(float(y), 1), "r": round(float(r), 1), "figure": figure})
        cv2.circle(img, (int(round(x)), int(round(y))), int(round(r)), lab_to_bgr((L, ab[0], ab[1])).tolist(), -1, cv2.LINE_AA)
        cv2.circle(ids, (int(round(x)), int(round(y))), int(round(r)) - 1, len(dots), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0) + rng.normal(0, 3, img.shape)
    cv2.imwrite(os.path.join(DATA, "plate.png"), np.clip(img, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(DATA, "plate_dots.png"), ids)
    with open(os.path.join(DATA, "plate.json"), "w") as f:
        json.dump({"digit": "74", "dots": dots}, f)
    print(f"plate.png: {len(dots)} dots, {sum(d['figure'] for d in dots)} inside the digit")


# ------------------------------------------------------------------ ขั้นที่ 17
SHADE_A, SHADE_B = (66, -40, 46), (50, -24, 22)                                     # L*, a*, b* ของเฉดปกติ 2 เฉด
ROWS, COLS, PITCH, RADIUS = 12, 16, 52, 20


def candy_colour(rng, kind):
    jitter = rng.normal(0, [2.5, 2.2, 2.2])
    if kind == "A":
        return np.array(SHADE_A) + jitter
    if kind == "B":
        return np.array(SHADE_B) + jitter
    if kind == "between":
        t = rng.uniform(0.4, 0.6)
        return (1 - t) * np.array(SHADE_A) + t * np.array(SHADE_B) + jitter
    if kind == "yellowish":
        return np.array(SHADE_A) + jitter + np.array([0, rng.uniform(8, 18), rng.uniform(0, 6)])
    if kind == "bluish":
        return np.array(SHADE_B) + jitter + np.array([0, rng.uniform(-4, 0), -rng.uniform(8, 18)])
    return np.array([45, 18, 30]) + jitter                                          # brown


def make_tray(rng, name, anomalies):
    h, w = ROWS * PITCH + 20, COLS * PITCH + 20
    img = np.full((h, w, 3), (52, 50, 48), np.float32)
    kinds = [str(k) for k in rng.choice(["A", "B"], ROWS * COLS)]
    for pos, kind in zip(rng.choice(ROWS * COLS, len(anomalies), replace=False), anomalies):
        kinds[pos] = kind
    items = []
    for i, kind in enumerate(kinds):
        cx = 10 + PITCH // 2 + (i % COLS) * PITCH + rng.uniform(-3, 3)
        cy = 10 + PITCH // 2 + (i // COLS) * PITCH + rng.uniform(-3, 3)
        r = RADIUS + rng.uniform(-1.5, 1.5)
        y0, y1, x0, x1 = int(cy - r - 2), int(cy + r + 3), int(cx - r - 2), int(cx + r + 3)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u, v = (xx - cx) / r, (yy - cy) / r
        d = np.hypot(u, v)
        body = lab_to_bgr(candy_colour(rng, kind))
        shade = np.clip(1.06 - 0.30 * ((u + 0.3) ** 2 + (v + 0.3) ** 2), 0.5, 1.06)
        col = body[None, None] * shade[..., None]
        spec = np.clip(1.5 * (1 - ((u + 0.4) ** 2 + (v + 0.45) ** 2) / 0.2 ** 2), 0, 1)
        col += (250 - col) * spec[..., None]
        alpha = np.clip((1.0 - d) * r, 0, 1)[..., None]                              # ขอบเรียบ 1 พิกเซล
        img[y0:y1, x0:x1] = alpha * col + (1 - alpha) * img[y0:y1, x0:x1]
        items.append({"id": i, "x": round(float(cx), 1), "y": round(float(cy), 1), "r": round(float(r), 1), "anomaly": int(kind not in "AB"), "kind": kind})
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    t = xx * np.cos(a) + yy * np.sin(a); t = (t - t.min()) / (t.max() - t.min())
    img = img * (1.0 - 0.22 * t)[..., None] + rng.normal(0, 3, img.shape)           # แสงไล่ระดับ 1.0 → 0.78
    cv2.imwrite(os.path.join(DATA, name), np.clip(img, 0, 255).astype(np.uint8))
    print(f"{name}: {len(items)} items, {sum(it['anomaly'] for it in items)} off-colour")
    return items


def make_trays():
    rng = np.random.default_rng(1)
    off = ["between"] * 4 + ["yellowish"] * 3 + ["bluish"] * 3 + ["brown"] * 2
    trays = {"tray_normal.png": make_tray(rng, "tray_normal.png", []), "tray_val.png": make_tray(rng, "tray_val.png", off), "tray_test.png": make_tray(rng, "tray_test.png", off)}
    with open(os.path.join(DATA, "tray.json"), "w") as f:
        json.dump(trays, f)


if __name__ == "__main__":
    make_plate()
    make_trays()

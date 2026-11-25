#!/usr/bin/env python3
"""สร้างภาพทดลองของ LAB 1 จาก images/game0.jpg (จำนวนลูกบอลเท่าภาพเดิมทุกภาพ: 150 ลูก)

  python tools/make_data.py        # รันใน container ที่โฟลเดอร์ week02/lab1_color/02_lab

data/game0_dim.jpg      แสงน้อย: ทุกช่องสีคูณ 0.35
data/game0_warm.jpg     แสงสีส้ม: B คูณ 0.55 · G คูณ 0.85 · R คงเดิม
data/game0_shadow.jpg   เงาไล่จากซ้ายไปขวา (คูณ 1.0 → 0.30) และ Gaussian noise sigma 8
data/game0_spot.jpg     ไฟส่องเฉพาะจุด: คูณ 0.25 + 0.75·exp(−d²/(2·280²)) โดย d = ระยะจากจุด (x 350, y 300) และ Gaussian noise sigma 8
data/illum_shadow.npy, data/illum_spot.npy   สนามแสงจริงของ 2 ภาพข้างบน (เฉลยของขั้นที่ 8)
data/game0_chart.png    ภาพเดิมที่วางแผ่นสีอ้างอิง 24 ช่องไว้ใต้แผงลูกบอล แล้วทำให้สีเพี้ยน:
                        ผสมช่องสีด้วยเมทริกซ์ MIX → คูณ B 0.60, G 0.80, R 1.00 → gamma 1.6 → noise sigma 2
data/chart.json         ตำแหน่งและสีจริง (B, G, R) ของแผ่นสีทั้ง 24 ช่อง
challenge/game0_twolights.jpg   โจทย์ท้าทาย: ไฟ 2 ดวงคนละสี ซ้ายสีส้ม (B×0.50, G×0.85) ขวาสีฟ้า (R×0.50, G×0.85)
                        ไล่ผสมกันตามแนวนอน · ความสว่างไล่จากบน 1.0 ลงล่าง 0.45 (ที่แถว 800) · Gaussian noise sigma 6
"""
import json
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..")
SRC = os.path.join(LAB, "..", "..", "..", "images", "game0.jpg")
DATA = os.path.join(LAB, "data")
CH = os.path.join(LAB, "challenge")

# สีของแผ่นสีอ้างอิง 24 ช่อง (R, G, B) แบบ ColorChecker
CHART_RGB = [(115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
             (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
             (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
             (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52)]
CHART_TOP, CHART_LEFT, PATCH, GAP = 850, 560, 56, 10         # แผ่นสี 4 แถว × 6 คอลัมน์
MIX = np.array([[0.90, 0.08, 0.02], [0.06, 0.88, 0.06], [0.02, 0.10, 0.88]], np.float32)   # แถว = ช่องขาออก B, G, R


def save(folder, name, img):
    os.makedirs(folder, exist_ok=True)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if name.endswith(".png"):
        cv2.imwrite(os.path.join(folder, name), out)
    else:
        cv2.imwrite(os.path.join(folder, name), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", name)


def main():
    img = cv2.imread(SRC).astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(0)

    save(DATA, "game0_dim.jpg", img * 0.35)
    save(DATA, "game0_warm.jpg", img * np.array([0.55, 0.85, 1.0], np.float32))

    ramp = np.tile(np.linspace(1.0, 0.30, w, dtype=np.float32), (h, 1))
    save(DATA, "game0_shadow.jpg", img * ramp[..., None] + rng.normal(0, 8, img.shape))
    np.save(os.path.join(DATA, "illum_shadow.npy"), ramp)

    spot = 0.25 + 0.75 * np.exp(-((xx - 350) ** 2 + (yy - 300) ** 2) / (2 * 280.0 ** 2))
    save(DATA, "game0_spot.jpg", img * spot[..., None] + rng.normal(0, 8, img.shape))
    np.save(os.path.join(DATA, "illum_spot.npy"), spot.astype(np.float32))

    # ---- ภาพที่มีแผ่นสีอ้างอิง ----
    scene = img.copy()
    x1 = CHART_LEFT + 6 * PATCH + 7 * GAP
    y1 = CHART_TOP + 4 * PATCH + 5 * GAP
    scene[CHART_TOP:y1, CHART_LEFT:x1] = 20
    patches = []
    for i, (r, g, b) in enumerate(CHART_RGB):
        y = CHART_TOP + GAP + (i // 6) * (PATCH + GAP)
        x = CHART_LEFT + GAP + (i % 6) * (PATCH + GAP)
        scene[y:y + PATCH, x:x + PATCH] = (b, g, r)
        patches.append({"id": i, "row": y, "col": x, "size": PATCH, "bgr": [b, g, r]})
    bad = (scene / 255.0) @ MIX.T
    bad = bad * np.array([0.60, 0.80, 1.00], np.float32)
    bad = 255.0 * np.power(np.clip(bad, 0, 1), 1.6)
    save(DATA, "game0_chart.png", bad + rng.normal(0, 2, img.shape))
    with open(os.path.join(DATA, "chart.json"), "w") as f:
        json.dump({"patches": patches}, f, indent=1)

    # ---- โจทย์ท้าทาย: ไฟ 2 ดวงคนละสี ----
    t = (xx / (w - 1))[..., None]
    warm = np.array([0.50, 0.85, 1.00], np.float32)
    cool = np.array([1.00, 0.85, 0.50], np.float32)
    light = (1 - t) * warm + t * cool
    light = light * (1.0 - 0.55 * np.clip(yy / 800.0, 0, 1))[..., None]
    save(CH, "game0_twolights.jpg", img * light + rng.normal(0, 6, img.shape))


if __name__ == "__main__":
    main()

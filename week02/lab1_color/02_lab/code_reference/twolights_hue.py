"""ขั้นที่ 18.1: วัดค่ากลางของ Hue ของลูกบอลสีเหลืองและสีเขียว แยกครึ่งซ้ายกับครึ่งขวาของภาพ
ตำแหน่งพิกเซลของแต่ละสีมาจาก game0.jpg (ช่วง Hue ของขั้นที่ 4) · ไม่แก้และไม่เรียก main ของ hue_mixture.py

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/twolights_hue.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

from count_balls_dt import COLORS, PANEL_ROWS, color_mask, find_image
from illumination_gp import divide_light, fit_gp, sample_light

LAB_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = LAB_DIR / "results"
IMAGES = {"game0.jpg": find_image("game0.jpg"), "game0_twolights.jpg": LAB_DIR / "challenge" / "game0_twolights.jpg"}
MEASURE = ["yellow", "green"]
BLUR = 5


def main():
    ref = cv2.imread(str(IMAGES["game0.jpg"]), cv2.IMREAD_COLOR)[:PANEL_ROWS]
    ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    masks = {name: color_mask(ref_hsv, COLORS[name]["h"]) > 0 for name in MEASURE}     # ตำแหน่งจาก game0.jpg
    half = ref.shape[1] // 2
    left = np.zeros(ref.shape[:2], bool)
    left[:, :half] = True
    out = {}
    for image_name, path in IMAGES.items():
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        panel = cv2.GaussianBlur(img, (BLUR, BLUR), 0)[:PANEL_ROWS]
        hsv_raw = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
        field, _, _ = fit_gp(*sample_light(hsv_raw[:, :, 2]), hsv_raw.shape[:2])       # สนามแสงของ V แบบขั้นที่ 9
        hsv_div = cv2.cvtColor(divide_light(panel, field), cv2.COLOR_BGR2HSV)
        out[image_name] = {}
        print(f"\n{image_name} (แผง {panel.shape}, แบ่งครึ่งที่คอลัมน์ {half})")
        for name in MEASURE:
            row = {}
            for side, region in (("left", left), ("right", ~left)):
                sel = masks[name] & region
                row[side] = {"pixels": int(sel.sum()),
                             "median_h": float(np.median(hsv_raw[:, :, 0][sel])),
                             "median_h_after_v_division": float(np.median(hsv_div[:, :, 0][sel])),
                             "median_s": float(np.median(hsv_raw[:, :, 1][sel])),
                             "median_v": float(np.median(hsv_raw[:, :, 2][sel])),
                             "median_bgr": [float(np.median(panel[:, :, c][sel])) for c in range(3)]}
                r = row[side]
                print(f"  {name:<7}{side:<6} {r['pixels']:>7} px · H {r['median_h']:.1f} (หลังหารสนามแสงของ V {r['median_h_after_v_division']:.1f})"
                      f" · S {r['median_s']:.0f} · V {r['median_v']:.0f} · BGR {r['median_bgr']}")
            row["left_minus_right_h"] = row["left"]["median_h"] - row["right"]["median_h"]
            out[image_name][name] = row
    with open(RESULT_DIR / "18_1_twolights_hue.json", "w", encoding="utf-8") as f:
        json.dump({"split_column": int(half), "hue_ranges_step4": {n: COLORS[n]["h"] for n in MEASURE}, "images": out},
                  f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {RESULT_DIR / '18_1_twolights_hue.json'}")


if __name__ == "__main__":
    main()

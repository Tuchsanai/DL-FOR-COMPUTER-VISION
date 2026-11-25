#!/usr/bin/env python3
"""สร้างภาพลูกบอลสังเคราะห์พร้อมป้ายรายพิกเซล สำหรับขั้นที่ 11–12 (ฝึกด้วยภาพสังเคราะห์ ทดสอบกับภาพจริง)

  python tools/make_synth.py        # รันใน container ที่โฟลเดอร์ week02/lab1_color/02_lab → data/synth/

สร้าง 40 ฉาก (seed 0) ฉากละ 480 × 640 พิกเซล · ลูกบอลมันวาว 6 สีเรียงแบบรังผึ้ง มีจุดแสงสะท้อนสีขาว ขอบเข้ม และบางลูกมีตัวอักษรสีขาว x2 / x3
สคริปต์นี้ไม่เปิดภาพจริงเลย · สิ่งเดียวที่มาจากภาพจริงคือ "ความรู้ของผู้ออกแบบ": Hue ของ 6 สี (ค่าที่วัดได้ในขั้นที่ 9) และสีพื้นหลังโดยประมาณ
ป้ายได้มาฟรีเพราะสคริปต์เป็นผู้วาดเอง: scene_NN_label.png  0 = พื้นหลัง · 1 แดง · 2 เหลือง · 3 เขียว · 4 ฟ้า · 5 น้ำเงิน · 6 ม่วง · 255 = ขอบของลูก (ไม่ใช้ฝึก)

แต่ละฉากถูกให้แสง 3 แบบ (ฉากและป้ายเดียวกัน ต่างกันที่แสงเท่านั้น) เพื่อใช้ทำ ablation ของ domain randomisation
  scene_NN_plain.jpg    ไม่สุ่มแสง: ความสว่าง 1.0 ไม่มีเงา ไม่มีสีของแสง · noise sigma 1
  scene_NN_bright.jpg   สุ่มเฉพาะความสว่าง: gain 0.30–1.00 · เงา (ทางลาดหรือไฟส่องเฉพาะจุด ค่าต่ำสุด 0.25–1.0) · noise sigma 0–9
  scene_NN_full.jpg     สุ่มครบ: แบบ bright + สีของแสง (แต่ละช่องสีคูณ 0.45–1.0) และ 40% ของฉากมีไฟ 2 สีไล่ผสมกันข้ามภาพ
synth.json              ค่าที่สุ่มได้ของทุกฉาก
../synth_preview.jpg    ภาพตัวอย่าง 3 ฉาก: plain · bright · full · ป้าย (ขอบสีขาวคือค่า 255)
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "synth")
N_SCENES, H, W, SS = 40, 480, 640, 2                          # SS = วาดใหญ่ 2 เท่าแล้วย่อ เพื่อให้ขอบเรียบ
HUES = {1: 178, 2: 23, 3: 62, 4: 95, 5: 109, 6: 148}          # Hue (สเกล OpenCV 0–179) ของ แดง เหลือง เขียว ฟ้า น้ำเงิน ม่วง
BACKGROUND = (66, 37, 32)                                     # B, G, R ของพื้นหลังสีน้ำเงินเข้ม


def hsv_to_bgr(h, s, v):
    px = np.uint8([[[int(round(h)) % 180, int(round(s)), int(round(v))]]])
    return cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def render_scene(rng):
    """วาดฉาก 1 ฉากใต้แสงขาว → ภาพ float32 (B, G, R) และป้ายรายพิกเซล"""
    hh, ww = H * SS, W * SS
    img = np.empty((hh, ww, 3), np.float32)
    img[:] = np.array(BACKGROUND, np.float32) * rng.uniform(0.7, 1.3)
    label = np.zeros((hh, ww), np.uint8)
    R = rng.uniform(30, 44) * SS                               # รัศมีของลูกบอลในฉากนี้ (ภาพจริงราว 38 พิกเซล)
    weights = rng.dirichlet(np.full(6, 1.5))                   # สัดส่วนของแต่ละสีต่างกันในแต่ละฉาก
    ox, oy = rng.uniform(-R, R, 2)
    balls, row, y = [], 0, oy
    while y < hh + R:
        x = ox + (R if row % 2 else 0)
        while x < ww + R:
            if rng.random() > 0.08:                            # 8% ของช่องปล่อยว่างให้เห็นพื้นหลัง
                balls.append((x, y, int(rng.choice(6, p=weights)) + 1))
            x += 2 * R
        y += R * np.sqrt(3); row += 1
    text_ids = set(rng.choice(len(balls), 2, replace=False).tolist())
    for i, (cx, cy, cls) in enumerate(balls):
        x0, x1 = int(max(cx - R - 2, 0)), int(min(cx + R + 3, ww))
        y0, y1 = int(max(cy - R - 2, 0)), int(min(cy + R + 3, hh))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u, v = (xx - cx) / R, (yy - cy) / R
        d = np.hypot(u, v)
        body = hsv_to_bgr(HUES[cls] + rng.uniform(-5, 5), rng.uniform(185, 235), rng.uniform(215, 250))
        lit = np.hypot(u + 0.30, v + 0.30)                     # ระยะจากจุดที่แสงตกกระทบ (ซ้ายบนของลูก)
        shade = np.clip(1.05 - 0.38 * lit ** 2, 0.35, 1.05)
        col = body[None, None] * shade[..., None]
        col += (255 - col) * (0.12 * np.clip(1 - lit / 0.9, 0, 1))[..., None]          # ด้านที่โดนแสงซีดลงเล็กน้อย
        col *= np.where(d > 0.90, 0.45, 1.0)[..., None]        # ขอบเข้ม
        ang = np.deg2rad(-35)
        hu, hv = u + 0.42, v + 0.45
        e = ((hu * np.cos(ang) - hv * np.sin(ang)) / 0.30) ** 2 + ((hu * np.sin(ang) + hv * np.cos(ang)) / 0.14) ** 2
        spec = np.clip(1.6 * (1 - e), 0, 1) + np.clip(1.6 * (1 - ((u + 0.62) ** 2 + (v + 0.16) ** 2) / 0.09 ** 2), 0, 1)
        spec = np.clip(spec, 0, 1) * rng.uniform(0.85, 1.0)
        col += (252 - col) * spec[..., None]                   # จุดแสงสะท้อนสีขาว = สีของแสง
        inside = d <= 1.0
        img[y0:y1, x0:x1][inside] = col[inside]
        lab = label[y0:y1, x0:x1]
        lab[inside] = 255
        lab[d <= 0.90] = cls
        if i in text_ids:                                       # ตัวอักษรสีขาวแบบลูก x2 / x3 · ป้ายยังเป็นสีของลูก
            text = str(rng.choice(["x2", "x3"]))
            scale = R / 42.0
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, max(int(3 * scale), 1))
            ink = np.zeros((hh, ww), np.uint8)                  # putText รับเฉพาะ uint8 จึงวาดลง mask แล้วผสมเข้าภาพ
            cv2.putText(ink, text, (int(cx - tw / 2), int(cy + th / 2)), cv2.FONT_HERSHEY_DUPLEX, scale, 255, max(int(3 * scale), 1), cv2.LINE_AA)
            img += (250 - img) * (ink.astype(np.float32) / 255)[..., None]
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    label = cv2.resize(label, (W, H), interpolation=cv2.INTER_NEAREST)
    return img, label, len(balls), R / SS


def random_light(rng, use_colour):
    """สนามแสงสุ่ม (H × W × 3): ความสว่างรวม × เงา × สีของแสง"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    p = {"gain": float(rng.uniform(0.30, 1.00)), "shadow": str(rng.choice(["none", "ramp", "spot"], p=[0.3, 0.35, 0.35]))}
    field = np.full((H, W), p["gain"], np.float32)
    a = rng.uniform(0, 2 * np.pi)
    t = (xx * np.cos(a) + yy * np.sin(a)); t = (t - t.min()) / (t.max() - t.min())    # 0 → 1 ตามทิศสุ่ม
    floor = float(rng.uniform(0.25, 1.0))
    if p["shadow"] == "ramp":
        field *= 1.0 - (1.0 - floor) * t
    elif p["shadow"] == "spot":
        sx, sy, sigma = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.35, 0.8) * W
        field *= floor + (1 - floor) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sigma ** 2))
    light = np.repeat(field[..., None], 3, axis=2)
    if use_colour:
        c1 = rng.uniform(0.45, 1.0, 3); c1 /= c1.max()
        p["cast"] = [round(float(v), 3) for v in c1]
        cast = np.broadcast_to(c1.astype(np.float32), (H, W, 3))
        if rng.random() < 0.4:                                  # ไฟ 2 ดวงคนละสี ไล่ผสมกันตามทิศสุ่ม
            c2 = rng.uniform(0.45, 1.0, 3); c2 /= c2.max()
            b = rng.uniform(0, 2 * np.pi)
            s = (xx * np.cos(b) + yy * np.sin(b)); s = ((s - s.min()) / (s.max() - s.min()))[..., None]
            cast = (1 - s) * c1.astype(np.float32) + s * c2.astype(np.float32)
            p["cast2"] = [round(float(v), 3) for v in c2]
        light = light * cast
    p["noise"] = float(rng.uniform(0, 9)); p["jpeg"] = int(rng.integers(70, 96))
    return light, p


def save(name, img, quality):
    cv2.imwrite(os.path.join(OUT, name), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    meta = []
    for i in range(N_SCENES):
        img, label, n_balls, radius = render_scene(rng)
        cv2.imwrite(os.path.join(OUT, f"scene_{i:02d}_label.png"), label)
        save(f"scene_{i:02d}_plain.jpg", img + rng.normal(0, 1, img.shape), 92)
        light, p_bright = random_light(rng, use_colour=False)
        save(f"scene_{i:02d}_bright.jpg", img * light + rng.normal(0, p_bright["noise"], img.shape), p_bright["jpeg"])
        light, p_full = random_light(rng, use_colour=True)
        save(f"scene_{i:02d}_full.jpg", img * light + rng.normal(0, p_full["noise"], img.shape), p_full["jpeg"])
        meta.append({"scene": i, "balls": n_balls, "radius": round(radius, 1), "bright": p_bright, "full": p_full})
        print(f"scene {i:02d}: {n_balls} balls, radius {radius:.1f}, full = {p_full}")
    with open(os.path.join(OUT, "synth.json"), "w") as f:
        json.dump({"classes": ["background", "red", "yellow", "green", "cyan", "blue", "purple"], "scenes": meta}, f, indent=1)

    # ภาพตัวอย่างสำหรับเปิดดู: 3 ฉาก × (plain · bright · full · ป้าย)
    palette = np.array([(40, 30, 30), (0, 0, 255), (0, 220, 255), (0, 200, 0), (255, 220, 0), (255, 60, 0), (220, 0, 200)] + [(0, 0, 0)] * 248 + [(255, 255, 255)], np.uint8)
    rows = []
    for i in (0, 1, 2):
        tiles = [cv2.imread(os.path.join(OUT, f"scene_{i:02d}_{kind}.jpg")) for kind in ("plain", "bright", "full")]
        tiles.append(palette[cv2.imread(os.path.join(OUT, f"scene_{i:02d}_label.png"), cv2.IMREAD_GRAYSCALE)])
        rows.append(np.hstack(tiles))
    cv2.imwrite(os.path.join(OUT, "..", "synth_preview.jpg"), cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()

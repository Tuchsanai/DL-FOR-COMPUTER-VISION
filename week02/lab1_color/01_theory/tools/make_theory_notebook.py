#!/usr/bin/env python3
"""สร้าง theory.ipynb ของ LAB 1 (sample code สั้น ๆ ของทฤษฎีข้อ 1-27) แล้วรันทุก cell

  python tools/make_theory_notebook.py     # รันใน container ที่โฟลเดอร์ week02/lab1_color/01_theory
  (ใช้ภาพจาก ../../../images/ และข้อมูลจาก ../02_lab/data/ · ถ้ายังไม่มีข้อมูล ให้รัน make_data.py, make_synth.py และ make_dots.py ใน ../02_lab/tools ก่อน)
"""
import os
import time

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
TH = os.path.join(HERE, "..")
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# LAB 1 · Notebook ทฤษฎี: สีสำหรับ computer vision

รันทีละ cell จากบนลงล่าง (Shift + Enter) · ทุกหัวข้อมีบรรทัด `# ลองเปลี่ยน` ให้แก้ค่าแล้วรันซ้ำเพื่อดูว่าผลเปลี่ยนอย่างไร
เลขข้อตรงกับ `README.md` ของโฟลเดอร์นี้ (ข้อ 1-27) · ทำ notebook นี้ให้จบก่อนเริ่ม LAB ใน `../02_lab/README.md`
ทั้ง notebook ใช้ CPU อย่างเดียว ไม่มี neural network · หัวข้อที่ใช้ Gaussian process, SVM และ mixture ฝึกบนตัวอย่างที่สุ่มมา จึงรันจบในไม่กี่วินาที
""")

code(r"""
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Loma", "DejaVu Sans"]     # ฟอนต์ที่มีอักษรไทย (มีอยู่ใน container)
IMG = "../../../images/"                                   # โฟลเดอร์ภาพของรีโป
DATA = "../02_lab/data/"                                   # ภาพและเฉลยของ LAB
print("OpenCV", cv2.__version__)

bal = cv2.imread(IMG + "balloon.jpg")                      # ลูกโป่ง 7 ลูก
game = cv2.imread(IMG + "game0.jpg")
panel = game[:800]                                         # แผงลูกบอล = 800 แถวบน (150 ลูก)
ref = cv2.imread(DATA + "balloon_ref.png", cv2.IMREAD_GRAYSCALE)   # เฉลย: 0 = พื้นหลัง, 1-7 = ลูกโป่งแต่ละลูก
ANSWER = {"red": 33, "yellow": 40, "green": 18, "cyan": 14, "blue": 26, "purple": 19}
RANGES = {"red": [(0, 7), (172, 179)], "yellow": [(18, 33)], "green": [(45, 75)],
          "cyan": [(85, 100)], "blue": [(103, 118)], "purple": [(140, 165)]}        # ช่วง Hue ตายตัวที่ LAB ใช้


def show(images, titles, size=4.2):
    '''แสดงภาพหลายภาพในแถวเดียว (ภาพ 3 ช่องถือว่าเป็น BGR)'''
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size))
    for a, im, t in zip(np.atleast_1d(ax), images, titles):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap="gray")
        a.set_title(t, fontsize=10); a.axis("off")
    plt.show()


def hue_masks(bgr, s_min=90, v_min=90):
    '''mask ของลูกบอลแต่ละสีจากช่วง Hue ตายตัว'''
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    out = {}
    for name, h_ranges in RANGES.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in h_ranges:
            m |= cv2.inRange(hsv, (lo, s_min, v_min), (hi, 255, 255))
        out[name] = m
    return out


def count_peaks(mask, window=61, min_dist=8):
    '''นับวัตถุกลมใน mask ด้วยยอดของ distance transform (ทฤษฎีข้อ 9)'''
    dist = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (0, 0), 2)
    peak = (cv2.dilate(dist, np.ones((window, window), np.uint8)) == dist) & (dist > min_dist)
    return cv2.connectedComponents(peak.astype(np.uint8))[0] - 1


def count_balls(bgr, window=61):
    return {name: count_peaks(m, window) for name, m in hue_masks(bgr).items()}
""")

# ------------------------------------------------------------------ 1
md(r"""
## 1 · ภาพคืออาร์เรย์ของตัวเลข

ภาพสีคือ NumPy array ขนาด (แถว, คอลัมน์, 3) · ลำดับช่องสีของ OpenCV คือ **B, G, R** · อ่านค่าด้วย `img[y, x]` คือแถวก่อนคอลัมน์
""")
code(r"""
print("shape", bal.shape, " dtype", bal.dtype)
y, x = 300, 560                                            # ลองเปลี่ยน: 60, 100 (ผนัง) หรือ 400, 370 (ลูกโป่งสีฟ้า)
b, g, r = bal[y, x]
print(f"bal[{y}, {x}] = B {b}  G {g}  R {r}")

B, G, R = cv2.split(bal)                                   # แยกเป็นภาพเทา 3 ภาพ
show([bal[..., ::-1].copy(), bal, R], ["ส่ง BGR ให้ matplotlib ตรง ๆ (สีผิด)", "สลับเป็น RGB แล้ว (สีถูก)", "ช่อง R: ลูกโป่งสีแดงสว่างที่สุด"])
""")

# ------------------------------------------------------------------ 2
md(r"""
## 2 · เลขคณิตของ `uint8`: วนกลับ กับ ตันที่ 255

`uint8` เก็บได้ 0-255 · NumPy บวกแล้ววนกลับ (mod 256) · `cv2.add` ตันที่ 255 · ทางที่ปลอดภัยคือคำนวณด้วย float แล้ว `np.clip`
""")
code(r"""
add = 100                                                  # ลองเปลี่ยน: 30, 100, 200
wrap = bal + np.uint8(add)                                 # NumPy: วนกลับ
sat = cv2.add(bal, np.full_like(bal, add))                 # OpenCV: ตันที่ 255
safe = np.clip(bal.astype(np.float32) + add, 0, 255).astype(np.uint8)

over = (bal.astype(np.int32) + add > 255).sum()
print(f"ค่าที่ผลบวกเกิน 255: {over:,} จาก {bal.size:,} ({over / bal.size:.2%})")
print("พิกเซล [300, 560]  เดิม", bal[300, 560], " NumPy", wrap[300, 560], " cv2.add", sat[300, 560])
print("float + clip ให้ผลเท่ากับ cv2.add ทุกพิกเซล:", np.array_equal(sat, safe))
show([bal, wrap, sat], ["ต้นฉบับ", f"NumPy: img + {add}", f"cv2.add(img, {add})"])
""")

# ------------------------------------------------------------------ 3
md(r"""
## 3 · สีเกิดขึ้นและถูกเก็บอย่างไร

จอผสมแสง 3 สีแบบบวก (R + G = เหลือง) · ค่าที่กล้องเห็น ≈ สีของผิววัตถุ × แสง คิดแยกช่องสี · ภาพเทาใช้น้ำหนัก 0.299R + 0.587G + 0.114B เพราะตาไวต่อสีเขียวมากที่สุด
""")
code(r"""
# (ก) ผสมแสงแบบบวก: วงกลม 3 วงในช่อง B, G, R
n = 300
yy, xx = np.mgrid[0:n, 0:n]
mix = np.zeros((n, n, 3), np.uint8)
for ch, (cx, cy) in zip((2, 1, 0), [(150, 108), (104, 188), (196, 188)]):      # ช่องที่ 2 = R, 1 = G, 0 = B
    mix[..., ch][(xx - cx) ** 2 + (yy - cy) ** 2 < 82 ** 2] = 255

# (ข) สีของผิว × แสง: คูณภาพเดิมด้วยสีของแสง แล้วเทียบกับไฟล์ของ LAB
light = np.array([0.55, 0.85, 1.00])                       # ลองเปลี่ยน: [1.0, 0.85, 0.5] (แสงสีฟ้า) หรือ [0.35, 0.35, 0.35] (แสงน้อย)
mine = np.clip(panel * light, 0, 255).astype(np.uint8)
warm = cv2.imread(DATA + "game0_warm.jpg")[:800]
print("ลูกบอลสีฟ้า [50, 330]  เดิม", panel[50, 330], " × แสง →", mine[50, 330], " ไฟล์ game0_warm.jpg", warm[50, 330])

# (ค) ภาพเทา: ถ่วงน้ำหนัก กับ เฉลี่ยตรง ๆ
gray_w = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
gray_m = panel.mean(axis=2).astype(np.uint8)
print("ลูกบอลสีเหลือง [50, 100]  ถ่วงน้ำหนัก", gray_w[50, 100], " เฉลี่ยตรง ๆ", gray_m[50, 100])
print("ลูกบอลสีน้ำเงิน [50, 177]  ถ่วงน้ำหนัก", gray_w[50, 177], " เฉลี่ยตรง ๆ", gray_m[50, 177])
show([mix, mine[:300, :500], gray_w[:300, :500], gray_m[:300, :500]], ["ผสมแสงแบบบวก", "ภาพเดิม × แสง", "เทาแบบถ่วงน้ำหนัก", "เทาแบบเฉลี่ยตรง ๆ"])
""")

# ------------------------------------------------------------------ 4
md(r"""
## 4 · ปริภูมิสี HSV

H = สีอะไร (มุมบนวงกลม, OpenCV เก็บ 0-179) · S = สดแค่ไหน · V = สว่างแค่ไหน · คูณ B, G, R ด้วยค่าเดียวกัน → H และ S เท่าเดิม V ลดอย่างเดียว
""")
code(r"""
hsv = cv2.cvtColor(bal, cv2.COLOR_BGR2HSV)
print("BGR", bal[300, 560], "→ HSV", hsv[300, 560])

b, g, r = bal[300, 560] / 255.0                            # คำนวณมือตามสูตร
M, m = max(b, g, r), min(b, g, r)
print(f"คำนวณมือ: V = {M * 255:.0f}  S = {(M - m) / M * 255:.0f}  H = {60 * (((g - b) / (M - m)) % 6) / 2:.1f}  (กรณี M = R)")

factor = 0.4                                               # ลองเปลี่ยน: 0.8, 0.4, 0.1
dim = (bal * factor).astype(np.uint8)
print(f"คูณ {factor}: HSV", cv2.cvtColor(dim, cv2.COLOR_BGR2HSV)[300, 560])

gray_px = np.uint8([[[200, 200, 201], [201, 200, 200], [200, 201, 200]]])     # สีเทา 3 พิกเซลที่ต่างกัน 1 ระดับ
print("H ของสีเทา 3 พิกเซล:", cv2.cvtColor(gray_px, cv2.COLOR_BGR2HSV)[0, :, 0], "← S ต่ำ ค่า H ไม่มีความหมาย")
""")

# ------------------------------------------------------------------ 5
md(r"""
## 5 · CIE Lab และความต่างของสี ΔE

L\* = ความสว่าง · a\* = เขียว↔แดง · b\* = น้ำเงิน↔เหลือง · ระยะ Euclidean ใน Lab (ΔE\*ab) ใกล้เคียงความต่างที่ตาเห็น · CIEDE2000 คือสูตรที่ปรับให้ตรงตามากขึ้น
""")
code(r"""
from skimage.color import deltaE_ciede2000

lab = cv2.cvtColor(bal.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)      # ภาพ float 0-1 → L 0-100, a และ b ราว -127 ถึง 127
lab8 = cv2.cvtColor(bal, cv2.COLOR_BGR2Lab)                              # ภาพ uint8 → L×255/100, a+128, b+128
POINTS = {"wall": (60, 100), "cyan": (400, 370), "red_heart": (300, 620), "red_round": (270, 480), "purple": (400, 100)}

a_name, b_name = "cyan", "wall"                            # ลองเปลี่ยน: ("red_heart", "red_round") หรือ ("red_heart", "cyan")
mean = lambda img, p: img[p[0] - 3:p[0] + 4, p[1] - 3:p[1] + 4].reshape(-1, 3).mean(0)     # ค่าเฉลี่ยของแพตช์ 7×7
la, lb = mean(lab, POINTS[a_name]), mean(lab, POINTS[b_name])
h = cv2.cvtColor(bal, cv2.COLOR_BGR2HSV)
dh = abs(int(h[POINTS[a_name]][0]) - int(h[POINTS[b_name]][0])); dh = min(dh, 180 - dh)
print(f"{a_name} Lab {la.round(1)}   {b_name} Lab {lb.round(1)}")
print(f"ผลต่าง Hue บนวงกลม {dh}   ΔE*ab {np.linalg.norm(la - lb):.1f}   CIEDE2000 {deltaE_ciede2000(la, lb):.1f}")
print("Lab 8 บิตของจุดเดียวกัน:", lab8[POINTS[a_name]], " · YCrCb:", cv2.cvtColor(bal, cv2.COLOR_BGR2YCrCb)[POINTS[a_name]])
""")

# ------------------------------------------------------------------ 6
md(r"""
## 6 · Histogram ของสี: 1 มิติ และ 2 มิติ

histogram ของ H มียอด 1 ยอดต่อสี 1 สี · histogram 2 มิติของ H กับ S แยกสีที่ H เท่ากันแต่ความสดต่างกัน (ผนังกับลูกโป่งสีฟ้า)
""")
code(r"""
hsv = cv2.cvtColor(bal, cv2.COLOR_BGR2HSV)
s_min = 40                                                 # ลองเปลี่ยน: 0 (นับทุกพิกเซล), 40, 120
vivid = (hsv[..., 1] >= s_min).astype(np.uint8)
h1 = cv2.calcHist([hsv], [0], vivid, [180], [0, 180]).ravel()                  # 1 มิติ: H 180 ช่อง
h2 = cv2.calcHist([hsv], [0, 1], None, [180, 64], [0, 180, 0, 256])            # 2 มิติ: H 180 ช่อง × S 64 ช่อง

bar = np.zeros((1, 180, 3), np.uint8); bar[0, :, 0] = np.arange(180); bar[0, :, 1:] = 255
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].bar(np.arange(180), h1, width=1, color=cv2.cvtColor(bar, cv2.COLOR_HSV2RGB)[0] / 255)
ax[0].set_xlabel("Hue (0-179)"); ax[0].set_title(f"histogram ของ Hue (พิกเซลที่ S ≥ {s_min})")
ax[1].imshow(np.log1p(h2.T), origin="lower", aspect="auto", extent=[0, 180, 0, 256], cmap="magma")
ax[1].set_xlabel("Hue"); ax[1].set_ylabel("Saturation"); ax[1].set_title("histogram 2 มิติของ H กับ S (สเกล log)")
plt.show()
band = (hsv[..., 0] >= 80) & (hsv[..., 0] <= 95)
print("พิกเซลที่ H 80-95: S ค่ากลางของผนัง", np.median(hsv[..., 1][band & (ref == 0)]), " ของลูกโป่งสีฟ้า", np.median(hsv[..., 1][band & (ref == 7)]))
""")

# ------------------------------------------------------------------ 7
md(r"""
## 7 · mask, `cv2.inRange`, bitwise และ IoU

mask = ภาพ 1 ช่อง ค่า 255 คือพิกเซลที่เลือก · IoU = พื้นที่ส่วนร่วม ÷ พื้นที่ส่วนรวม ของ mask กับเฉลย (1 = ตรงกันทุกพิกเซล)
""")
code(r"""
hsv = cv2.cvtColor(bal, cv2.COLOR_BGR2HSV)
low = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))          # แดงช่วงต้นแกน H
high = cv2.inRange(hsv, (170, 100, 100), (179, 255, 255))      # แดงช่วงปลายแกน H     ลองเปลี่ยน: 170 เป็น 160 หรือ 175
red = cv2.bitwise_or(low, high)
truth = np.isin(ref, [3, 5]).astype(np.uint8) * 255            # เฉลยของลูกโป่งสีแดง 2 ลูก


def iou(mask, truth):
    inter = cv2.countNonZero(cv2.bitwise_and(mask, truth))
    union = cv2.countNonZero(cv2.bitwise_or(mask, truth))
    return inter / union


print(f"ช่วงเดียว (H 0-10)   พื้นที่ {cv2.countNonZero(low):6,}  IoU {iou(low, truth):.3f}")
print(f"สองช่วงรวมกัน         พื้นที่ {cv2.countNonZero(red):6,}  IoU {iou(red, truth):.3f}")
show([low, red, cv2.bitwise_and(bal, bal, mask=red)], ["mask ช่วงเดียว", "bitwise_or ของสองช่วง", "bitwise_and(img, img, mask=red)"])
""")

# ------------------------------------------------------------------ 8
md(r"""
## 8 · Morphology และ connected components

erosion หดบริเวณสีขาว · dilation ขยาย · opening ลบจุดขาวเล็ก · closing อุดรูเล็ก · connected components นับกลุ่มพิกเซลที่ติดกัน
erosion แยกลูกบอลที่แตะกันได้ แต่ขนาด kernel ค่าเดียวไม่เหมาะกับทุกลูก
""")
code(r"""
masks = hue_masks(panel)
k = 25                                                     # ลองเปลี่ยน: 5, 25, 45  (เฉลย: 150 ลูก · สีเหลือง 40 ลูก)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
counts = {}
for name, m in masks.items():
    n, labels, stats, centers = cv2.connectedComponentsWithStats(cv2.erode(m, kernel), connectivity=8)
    counts[name] = n - 1                                   # กลุ่มที่ 0 คือพื้นหลัง
print(f"erosion kernel {k}: {counts}  รวม {sum(counts.values())}")
print("ไม่ทำ erosion: สีเหลืองมี", cv2.connectedComponents(masks["yellow"])[0] - 1, "ชิ้น")

y = masks["yellow"][560:800, 0:400]
k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
contours, _ = cv2.findContours(y, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
filled = np.zeros_like(y); cv2.drawContours(filled, contours, -1, 255, -1)      # วาดทึบจากเส้นขอบนอก = ถมรูทุกรู
show([y, cv2.morphologyEx(y, cv2.MORPH_OPEN, k5), filled, cv2.erode(y, kernel)],
     ["mask สีเหลือง (ตัดมาบางส่วน)", "opening 5×5", "ถมรูด้วยเส้นขอบนอก", f"erosion {k}×{k}"])
""")

# ------------------------------------------------------------------ 9
md(r"""
## 9 · Distance transform และ watershed

distance transform = ระยะจากพิกเซลสีขาวไปยังพิกเซลสีดำที่ใกล้ที่สุด · จุดกลางของวัตถุกลมคือยอดของค่านี้
watershed ปล่อยน้ำจาก marker ของแต่ละวัตถุ แล้วแบ่งเขตตรงที่น้ำจากสอง marker มาชนกัน
""")
code(r"""
window = 61                                                # ลองเปลี่ยน: 21, 41, 61, 121  (เส้นผ่านศูนย์กลางของลูกบอลราว 55 พิกเซล)
counts = count_balls(panel, window)
print(f"หน้าต่าง {window}: {counts}  รวม {sum(counts.values())}  (เฉลย 150)")

m = hue_masks(panel)["yellow"]
dist = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 2)
peak = (cv2.dilate(dist, np.ones((window, window), np.uint8)) == dist) & (dist > 8)

# watershed: marker = ยอดแต่ละยอด (หมายเลข 2, 3, ...) · หมายเลข 1 = พื้นหลัง · 0 = ยังไม่รู้ ให้ watershed ตัดสิน
n, markers = cv2.connectedComponents(peak.astype(np.uint8))
markers = markers.astype(np.int32) + 1
markers[(m > 0) & ~peak] = 0
cv2.watershed(panel, markers)                              # หลังรัน: -1 = เส้นแบ่งระหว่างวัตถุ
print("watershed แบ่ง mask สีเหลืองเป็น", len(np.unique(markers[markers > 1])), "ลูก")
vis = (markers[560:800, 0:400] * 37 % 255).astype(np.uint8); vis[markers[560:800, 0:400] <= 1] = 0
show([m[560:800, 0:400], dist[560:800, 0:400], vis], ["mask สีเหลือง", "distance transform", "ผลของ watershed (1 ระดับเทา = 1 ลูก)"])
""")

# ------------------------------------------------------------------ 10
md(r"""
## 10 · Alpha blending

`out = α·F + (1 − α)·B` คำนวณด้วย float · เบลอ mask ให้ขอบมีค่าระหว่าง 0 กับ 1 แล้วขอบของวัตถุที่นำไปวางจะไม่เป็นขั้นบันได
""")
code(r"""
bg = cv2.resize(cv2.imread(IMG + "Taj_Mahal.jpg"), (bal.shape[1], bal.shape[0]))
mask = (ref == 5).astype(np.uint8) * 255                   # ลูกโป่งหัวใจจากเฉลย     ลองเปลี่ยน: ref == 7 (ลูกโป่งสีฟ้า)
feather = 5                                                # ลองเปลี่ยน: 1 (ไม่เบลอ), 5, 21  (ต้องเป็นเลขคี่)
alpha = cv2.GaussianBlur(mask, (feather, feather), 0).astype(np.float32) / 255
alpha = alpha[..., None]                                   # (แถว, คอลัมน์, 1) ให้คูณกับภาพ 3 ช่องได้
out = (alpha * bal + (1 - alpha) * bg).astype(np.uint8)

bgra = np.dstack([bal, (alpha[..., 0] * 255).astype(np.uint8)])     # ภาพตัด 4 ช่อง: B, G, R, alpha (บันทึกเป็น PNG ได้)
print("ภาพตัด BGRA:", bgra.shape, " · พิกเซลที่ alpha อยู่ระหว่าง 0 กับ 1:", int(((alpha > 0) & (alpha < 1)).sum()))
show([out, out[172:212, 585:645]], ["ลูกโป่งบนภาพทัชมาฮาล", f"ซูมขอบบน (เบลอ mask {feather}×{feather})"])
""")

# ------------------------------------------------------------------ 11
md(r"""
## 11 · พื้นฐาน machine learning ที่ LAB นี้ใช้

พิกเซล 1 พิกเซล = จุด 1 จุดในปริภูมิสี (feature 3 ค่า) · ป้ายกำกับมาจากเส้นที่ลากบนภาพไม่กี่เส้น
ข้อควรระวัง: พิกเซลที่อยู่ติดกันแทบเหมือนกัน ถ้าแบ่ง train/test ระดับพิกเซล คะแนนจะสูงเกินจริง
""")
code(r"""
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

CLASSES = ["wall", "orange", "red", "yellow_green", "purple", "cyan"]
REF_TO_CLASS = np.array([0, 1, 1, 2, 3, 2, 4, 5])          # หมายเลขลูกโป่งในเฉลย → คลาสสี
STROKES = {                                                 # คลาส → เส้นที่ลาก ((แถว, คอลัมน์) ต้นเส้น, ปลายเส้น) ชุดเดียวกับขั้นที่ 6 ของ LAB
    0: [((30, 30), (30, 760)), ((60, 60), (280, 60)), ((150, 520), (150, 770)), ((512, 20), (512, 770)), ((200, 150), (120, 250))],
    1: [((190, 180), (350, 250)), ((230, 700), (330, 760)), ((380, 780), (460, 785))],
    2: [((200, 610), (490, 610)), ((380, 490), (430, 770)), ((210, 500), (330, 470))],
    3: [((80, 370), (290, 370)), ((180, 280), (180, 470))],
    4: [((300, 100), (480, 160)), ((390, 20), (390, 240))],
    5: [((320, 370), (490, 370)), ((400, 275), (400, 465))],
}
ys, xs, labels, groups = [], [], [], []
for cls, segs in STROKES.items():
    for p, q in segs:
        m = np.zeros(bal.shape[:2], np.uint8)
        cv2.line(m, p[::-1], q[::-1], 1, 1)                # cv2.line รับจุดเป็น (x, y)
        a, b = np.nonzero(m)
        ys.append(a); xs.append(b); labels.append(np.full(a.size, cls)); groups.append(np.full(a.size, len(groups)))
ys, xs, labels, groups = [np.concatenate(v) for v in (ys, xs, labels, groups)]

lab8 = cv2.cvtColor(cv2.GaussianBlur(bal, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
X, truth = lab8[ys, xs], REF_TO_CLASS[ref]
print(f"พิกเซลที่มีป้าย {len(labels):,} พิกเซล ({len(labels) / truth.size:.1%} ของภาพ) จาก {groups.max() + 1} เส้น")

model = KNeighborsClassifier(5)                            # ลองเปลี่ยน: KNeighborsClassifier(1) หรือ (51)
cv_pixel = cross_val_score(model, X, labels, cv=KFold(5, shuffle=True, random_state=0)).mean()
cv_stroke = cross_val_score(model, X, labels, cv=GroupKFold(5), groups=groups).mean()
pred = model.fit(X, labels).predict(lab8.reshape(-1, 3)).reshape(truth.shape)
iou_c = [((pred == k) & (truth == k)).sum() / ((pred == k) | (truth == k)).sum() for k in range(6)]
print(f"CV แบ่งระดับพิกเซล {cv_pixel:.3f} · CV แบ่งระดับเส้น {cv_stroke:.3f} · accuracy จริงทั้งภาพ {(pred == truth).mean():.3f}")
print("IoU รายคลาส:", dict(zip(CLASSES, [round(float(v), 3) for v in iou_c])), " mIoU", round(float(np.mean(iou_c)), 3))
print(f"ทายว่าเป็น wall ทุกพิกเซล: accuracy {(truth == 0).mean():.3f} · mIoU {(truth == 0).mean() / 6:.3f}")
""")

# ------------------------------------------------------------------ 12
md(r"""
## 12 · k-means

แบ่งข้อมูลเป็น K กลุ่มโดยไม่ใช้ป้าย: (1) ให้ทุกจุดไปอยู่กับจุดกลางที่ใกล้ที่สุด (2) ย้ายจุดกลางไปที่ค่าเฉลี่ยของกลุ่ม ทำซ้ำจนนิ่ง
ต้องกำหนด K เอง · silhouette score ช่วยเลือก K
""")
code(r"""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

blur = cv2.GaussianBlur(panel, (5, 5), 0)
hsv_p = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
ball = (hsv_p[..., 1] >= 90) & (hsv_p[..., 2] >= 90)       # พิกเซลลูกบอล = สีสดและสว่างพอ
lab_p = cv2.cvtColor(blur.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
ab = lab_p[ball][:, 1:]                                    # feature = (a*, b*)     ลองเปลี่ยน: blur[ball].astype(np.float32) เพื่อจัดกลุ่มใน B, G, R
pick = np.random.default_rng(0).choice(len(ab), 20000, replace=False)       # ฝึกบนตัวอย่าง 20,000 พิกเซล

K = 6                                                      # ลองเปลี่ยน: 4, 6, 8
km = KMeans(K, n_init=5, random_state=0).fit(ab[pick])     # ค่าเริ่มต้น k-means++ · random_state ตรึงผลให้เท่าเดิมทุกรอบ
labels_km = km.predict(ab)
sil = silhouette_score(ab[pick][:4000], km.predict(ab[pick][:4000]))
full = np.full(ball.shape, -1); full[ball] = labels_km
per_group = sorted(count_peaks((full == g).astype(np.uint8)) for g in range(K))
print(f"K = {K}: objective {km.inertia_:,.0f} · silhouette {sil:.3f} · จำนวนลูกของแต่ละกลุ่ม {per_group} รวม {sum(per_group)}  (เฉลย [14, 18, 19, 26, 33, 40])")

quant = np.full(panel.shape, 255, np.uint8)
for g in range(K):
    quant[full == g] = blur[full == g].mean(0)             # ระบายทุกพิกเซลด้วยสีเฉลี่ยของกลุ่ม
show([panel, quant], ["แผงลูกบอล", f"k-means K = {K}"], size=5)
""")

# ------------------------------------------------------------------ 13
md(r"""
## 13 · Gaussian mixture model และ EM

k-means แบบนุ่ม: แต่ละกลุ่มเป็น Gaussian ที่มีรูปร่างของตัวเอง (วงรี) · ทุกพิกเซลได้ความน่าจะเป็นของแต่ละกลุ่ม แทนการชี้ขาดกลุ่มเดียว
BIC ใช้เลือก K: ให้ดูว่าเส้นกราฟหักศอกที่ไหน ไม่ใช่ดูค่าต่ำสุดอย่างเดียว
""")
code(r"""
from sklearn.mixture import GaussianMixture

S = ab[pick][:6000]                                        # ลองเปลี่ยน: 2000 หรือ 20000 ตัวอย่าง (ดูเวลาและค่า BIC)
for k in range(2, 9):
    g = GaussianMixture(k, covariance_type="full", random_state=0).fit(S)
    print(f"K = {k}: BIC {g.bic(S):10,.0f}")

gmm = GaussianMixture(6, covariance_type="full", n_init=3, random_state=0).fit(ab[pick])
post = gmm.predict_proba(ab)                               # (จำนวนพิกเซล, 6) แต่ละแถวรวมกันได้ 1
conf = post.max(axis=1)
print(f"พิกเซลที่ความน่าจะเป็นสูงสุดต่ำกว่า 0.9: {(conf < 0.9).mean():.2%}")
for j in range(6):
    sd = np.sqrt(np.linalg.eigvalsh(gmm.covariances_[j]))[::-1]
    print(f"  กลุ่ม {j}: จุดกลาง (a*, b*) {gmm.means_[j].round(1)} · ส่วนเบี่ยงเบนมาตรฐาน แกนยาว {sd[0]:.1f} แกนสั้น {sd[1]:.1f}")
conf_map = np.zeros(ball.shape, np.float32); conf_map[ball] = conf
plt.figure(figsize=(6, 4.6)); plt.imshow(conf_map[:330, :420], vmin=0.3, vmax=1); plt.colorbar(); plt.axis("off")
plt.title("ความน่าจะเป็นสูงสุดของแต่ละพิกเซล (ต่ำที่ขอบลูกบอล)"); plt.show()
""")

# ------------------------------------------------------------------ 14
md(r"""
## 14 · ตัวจำแนกสีของพิกเซล (supervised)

ใช้พิกเซลบนเส้นที่ลาก (ข้อ 11) ฝึกตัวจำแนก 5 แบบ แล้วทำนายทุกพิกเซลของภาพ · วัดด้วย mIoU เทียบกับเฉลย
""")
code(r"""
import time
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class NearestMean:
    '''จำแนกด้วยระยะ Euclidean ไปยังค่าเฉลี่ยของแต่ละคลาส'''
    def fit(self, X, y):
        self.mu = np.stack([X[y == k].mean(0) for k in range(6)]); return self
    def predict(self, X):
        return ((X[:, None] - self.mu[None]) ** 2).sum(2).argmin(1)


models = {
    "nearest-mean (Euclidean)": NearestMean(),
    "QDA (Mahalanobis)": QuadraticDiscriminantAnalysis(reg_param=0.01),
    "kNN (k=5)": KNeighborsClassifier(5),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),          # ลองเปลี่ยน: C=0.1 หรือ gamma=50
    "random forest": RandomForestClassifier(100, random_state=0),                    # ลองเปลี่ยน: จำนวนต้นไม้ 5 หรือ 300
}
X_all = lab8.reshape(-1, 3)
best = None
for name, model in models.items():
    t = time.time()
    pred = model.fit(X, labels).predict(X_all).reshape(truth.shape)
    ious = [((pred == k) & (truth == k)).sum() / ((pred == k) | (truth == k)).sum() for k in range(6)]
    print(f"{name:26s} accuracy {(pred == truth).mean():.3f}  mIoU {np.mean(ious):.3f}  ({time.time() - t:.1f} วินาที)")
    if best is None or np.mean(ious) > best[0]:
        best = (np.mean(ious), name, pred)
PALETTE = np.array([(200, 200, 200), (0, 165, 255), (0, 0, 255), (0, 255, 200), (200, 100, 150), (255, 255, 0)], np.uint8)   # BGR ของแต่ละคลาส
show([bal, PALETTE[best[2]]], ["balloon.jpg", f"แผนที่คลาสของ {best[1]}"], size=5)
""")

# ------------------------------------------------------------------ 15
md(r"""
## 15 · สถิติบนวงกลมและ von Mises mixture

Hue เป็นมุม · ค่าเฉลี่ยแบบบวกแล้วหารใช้กับสีแดงไม่ได้ (H 2 กับ H 178 เฉลี่ยได้ 90 = สีฟ้าอมเขียว)
ค่าเฉลี่ยบนวงกลม = มุมของผลรวมเวกเตอร์ (cos, sin) · von Mises คือการแจกแจงรูประฆังบนวงกลม
""")
code(r"""
from scipy.special import i0

hues = np.array([2, 4, 176, 178])                          # ลองเปลี่ยน: [10, 20, 30] (ไม่คร่อมศูนย์) หรือ [0, 45, 90, 135] (กระจายรอบวง)
theta = hues * 2 * np.pi / 180                             # H 0-179 → มุม 0-2π
C, S_ = np.cos(theta).mean(), np.sin(theta).mean()
circ = (np.arctan2(S_, C) % (2 * np.pi)) * 180 / (2 * np.pi)
print(f"H = {hues.tolist()}: ค่าเฉลี่ยตรง ๆ {hues.mean():.1f} · ค่าเฉลี่ยบนวงกลม {circ:.1f} · R = {np.hypot(C, S_):.3f}")

# พิกเซลสีแดงจริงของ game0.jpg (H ห่างจาก 0 ไม่เกิน 15 บนวงกลม)
h = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)[..., 0][ball].astype(int)
red_h = h[np.minimum(h, 180 - h) <= 15]
t = red_h * 2 * np.pi / 180
print(f"ลูกบอลสีแดง {len(red_h):,} พิกเซล: ค่าเฉลี่ยตรง ๆ {red_h.mean():.1f} · ค่าเฉลี่ยบนวงกลม {(np.arctan2(np.sin(t).mean(), np.cos(t).mean()) % (2 * np.pi)) * 90 / np.pi:.1f}")

x = np.linspace(-np.pi, np.pi, 400)
for kappa in (0.5, 2, 8, 40):                              # ลองเปลี่ยน: เพิ่มค่า 200
    plt.plot(x * 90 / np.pi, np.exp(kappa * np.cos(x)) / (2 * np.pi * i0(kappa)), label=f"kappa = {kappa}")
plt.xlabel("ระยะจาก mu บนแกน Hue (หน่วยของ OpenCV)"); plt.ylabel("ความหนาแน่น"); plt.legend(); plt.title("von Mises: kappa มาก = ระฆังแคบ"); plt.show()
""")

# ------------------------------------------------------------------ 16
md(r"""
## 16 · แสงเปลี่ยนและ colour constancy

แสงน้อยลงเท่ากันทุกช่องสี → V ลดอย่างเดียว · แสงมีสี → H เลื่อน · เงา → แสงน้อยลงไม่เท่ากันในแต่ละบริเวณ
แก้ด้วยการประมาณแสงแล้วหารออก: white-patch (จุดแสงสะท้อนคือสีของแสง) · gray-world · flat-field (หารด้วยสนามแสง)
""")
code(r"""
name = "game0_warm.jpg"                                    # ลองเปลี่ยน: game0_dim.jpg, game0_shadow.jpg, game0_spot.jpg
img = cv2.imread(DATA + name)[:800]
BALLS = {"red": (50, 790), "yellow": (50, 100), "green": (115, 62), "cyan": (50, 330), "blue": (50, 177), "purple": (115, 138)}
med = lambda im, p: np.median(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[p[0] - 8:p[0] + 8, p[1] - 8:p[1] + 8].reshape(-1, 3), axis=0).astype(int)
for c, p in BALLS.items():
    print(f"{c:7s} HSV เดิม {med(panel, p)}   {name} {med(img, p)}")

light = np.percentile(img.reshape(-1, 3), 99.9, axis=0)    # white-patch: ค่าสูงสุดของแต่ละช่องสี = สีของแสง     ลองเปลี่ยน: 99.9 เป็น 90
white_patch = np.clip(img / light * 255, 0, 255).astype(np.uint8)
mean = img.reshape(-1, 3).mean(0)
gray_world = np.clip(img * (mean.mean() / mean), 0, 255).astype(np.uint8)         # gray-world: ทำให้ค่าเฉลี่ยของ 3 ช่องเท่ากัน
print("สีของแสงที่ white-patch ประมาณได้ (B, G, R หาร 255):", (light / 255).round(2))
for t, im in [("ไม่แก้", img), ("white-patch", white_patch), ("gray-world", gray_world)]:
    c = count_balls(im)
    print(f"{t:12s} นับด้วยช่วง HSV ตายตัวได้ {sum(c.values())}  {'ตรงเฉลยทุกสี' if c == ANSWER else c}")
show([img, white_patch, gray_world], [name, "white-patch", "gray-world"], size=4.6)
""")

# ------------------------------------------------------------------ 17
md(r"""
## 17 · Gaussian process

GP ทำนายทั้งค่าเฉลี่ยและความไม่แน่ใจ · kernel RBF กำหนดว่าฟังก์ชันเปลี่ยนเร็วได้แค่ไหน (length scale) · WhiteKernel คือ noise ของตัวอย่าง
ไกลจากตัวอย่างเท่าไร ความไม่แน่ใจยิ่งมาก · เวลาฝึกโตตาม n³ จึงใช้ตัวอย่างหลักร้อย ไม่ใช่ทุกพิกเซล
""")
code(r"""
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

spot = cv2.GaussianBlur(cv2.imread(DATA + "game0_spot.jpg")[:800], (5, 5), 0)
V = cv2.cvtColor(spot, cv2.COLOR_BGR2HSV)[..., 2]
H, W = V.shape
# ตัวอย่างของแสง: เปอร์เซ็นไทล์ที่ 99 ของ V ในช่อง 80×80 (จุดแสงสะท้อนบนลูกบอล) → 130 ตัวอย่าง
samples = np.array([(x + 40, y + 40, np.percentile(V[y:y + 80, x:x + 80], 99) / 255) for y in range(0, H, 80) for x in range(0, W, 80)])

# (ก) 1 มิติ: ตัวอย่างของแถว y = 280 โดยตัดช่วงกลางออกให้เป็นช่องว่าง
row = samples[samples[:, 1] == 280]
gap = (420, 780)                                           # ลองเปลี่ยน: (0, 0) ไม่มีช่องว่าง หรือ (200, 900) ช่องว่างกว้าง
keep = (row[:, 0] < gap[0]) | (row[:, 0] > gap[1])
kernel = ConstantKernel(1.0) * RBF(0.3, (0.05, 5.0)) + WhiteKernel(0.01)       # พิกัดหน่วยพันพิกเซล
gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0).fit(row[keep, :1] / 1000, row[keep, 2])
xs_ = np.linspace(0, W, 300)
mean, std = gp.predict(xs_[:, None] / 1000, return_std=True)
print("kernel หลังฝึก:", gp.kernel_)
plt.figure(figsize=(8, 3.6))
plt.fill_between(xs_, mean - 2 * std, mean + 2 * std, alpha=0.25, label="ค่าเฉลี่ย ± 2 ส่วนเบี่ยงเบนมาตรฐาน")
plt.plot(xs_, mean, label="ค่าเฉลี่ยของ GP"); plt.plot(row[keep, 0], row[keep, 2], "ko", label="ตัวอย่างที่ใช้")
plt.plot(row[~keep, 0], row[~keep, 2], "o", mfc="none", mec="red", label="ตัวอย่างที่ตัดออก"); plt.xlabel("คอลัมน์"); plt.legend(fontsize=8); plt.show()

# (ข) 2 มิติ: สนามแสงทั้งภาพ → หารออก (flat-field) → นับด้วยช่วง HSV ตายตัว
gp2 = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(0.3, (0.2, 5.0)) + WhiteKernel(0.01), normalize_y=True, random_state=0)
gp2.fit(samples[:, :2] / 1000, samples[:, 2])
gy, gx = np.mgrid[0:H:8, 0:W:8]                            # ทำนายทุก 8 พิกเซล แล้วขยายกลับ
field = cv2.resize(gp2.predict(np.c_[gx.ravel(), gy.ravel()] / 1000).reshape(gy.shape).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
flat = np.clip(spot / np.clip(field, 0.02, None)[..., None], 0, 255).astype(np.uint8)
truth_field = np.load(DATA + "illum_spot.npy")[:800]
rmse = np.sqrt(((field / field.mean() - truth_field / truth_field.mean()) ** 2).mean())
print(f"ก่อนปรับแสงนับได้ {sum(count_balls(spot).values())} · หลัง flat-field นับได้ {sum(count_balls(flat).values())} · RMSE ของสนามแสง {rmse:.4f}")
show([spot, field, flat], ["game0_spot.jpg", "สนามแสงจาก GP", "หลัง flat-field"], size=4.6)
""")
md(r"""
GP ใช้เป็นตัวจำแนกได้ด้วย · สิ่งที่ได้เพิ่มจากตัวจำแนกของข้อ 14 คือ **ความไม่แน่ใจ** ของแต่ละพิกเซล ซึ่งบอกว่าควรขอป้ายเพิ่มตรงไหน (active learning)
""")
code(r"""
from sklearn.gaussian_process import GaussianProcessClassifier

n_train = 300                                              # ลองเปลี่ยน: 100, 300, 600 (ดูเวลาที่เพิ่มขึ้น · LAB ใช้ 400)
sel = np.random.default_rng(0).choice(len(labels), n_train, replace=False)
scaler = StandardScaler().fit(X)
t = time.time()
gpc = GaussianProcessClassifier(ConstantKernel(1.0) * RBF(1.0), random_state=0).fit(scaler.transform(X[sel]), labels[sel])
grid = lab8[::8, ::8]                                      # ทำนายทุก 8 พิกเซล
proba = gpc.predict_proba(scaler.transform(grid.reshape(-1, 3))).reshape(grid.shape[0], grid.shape[1], -1)
uncertainty = 1 - proba.max(axis=2)                        # 0 = มั่นใจเต็มที่
wrong = proba.argmax(axis=2) != truth[::8, ::8]
print(f"GP classifier ฝึกด้วย {n_train} พิกเซล ใช้ {time.time() - t:.1f} วินาที · accuracy {(~wrong).mean():.3f}")
print(f"ความไม่แน่ใจเฉลี่ย: พิกเซลที่ทายผิด {uncertainty[wrong].mean():.3f} · พิกเซลที่ทายถูก {uncertainty[~wrong].mean():.3f}")
plt.figure(figsize=(6.5, 4.2)); plt.imshow(uncertainty, cmap="magma"); plt.colorbar(); plt.axis("off")
plt.title("ความไม่แน่ใจของ GP classifier (สว่าง = ควรขอป้ายเพิ่ม)"); plt.show()
""")

# ------------------------------------------------------------------ 18
md(r"""
## 18 · การปรับเทียบสีเป็น regression

แผ่นสีอ้างอิงให้คู่ข้อมูล (สีที่กล้องเห็น → สีจริง) 24 คู่ · เรียนฟังก์ชันแก้สีจาก 18 คู่ ทดสอบกับ 6 คู่ที่ไม่ได้ใช้ฝึก วัดด้วย ΔE
""")
code(r"""
from skimage.color import rgb2lab
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

chart_img = cv2.imread(DATA + "game0_chart.png")
patches = json.load(open(DATA + "chart.json"))["patches"]
seen = np.array([chart_img[p["row"] + 8:p["row"] + p["size"] - 8, p["col"] + 8:p["col"] + p["size"] - 8].reshape(-1, 3).mean(0) for p in patches]) / 255
true = np.array([p["bgr"] for p in patches]) / 255.0
test = np.arange(24) % 4 == 3                              # ช่องที่ 3, 7, 11, 15, 19, 23 เก็บไว้ทดสอบ
train = ~test
dE = lambda a, b: deltaE_ciede2000(rgb2lab(np.clip(a, 0, 1)[:, ::-1]), rgb2lab(np.clip(b, 0, 1)[:, ::-1])).mean()

print(f"ไม่แก้สี: ΔE ชุดฝึก {dE(seen[train], true[train]):.2f} · ชุดทดสอบ {dE(seen[test], true[test]):.2f}")
linear = LinearRegression(fit_intercept=False).fit(seen[train], true[train])           # เมทริกซ์ 3×3
print(f"เมทริกซ์ 3×3: ΔE ชุดฝึก {dE(linear.predict(seen[train]), true[train]):.2f} · ชุดทดสอบ {dE(linear.predict(seen[test]), true[test]):.2f}")
for degree in (2, 3, 4):                                   # ลองเปลี่ยน: เพิ่มดีกรี 5 หรือ 6
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression()).fit(seen[train], true[train])
    print(f"polynomial ดีกรี {degree}: ΔE ชุดฝึก {dE(model.predict(seen[train]), true[train]):.2f} · ชุดทดสอบ {dE(model.predict(seen[test]), true[test]):.2f}")

fixed = np.clip(linear.predict(chart_img.reshape(-1, 3) / 255.0) * 255, 0, 255).astype(np.uint8).reshape(chart_img.shape)
print("นับลูกบอล: ก่อนแก้สี", sum(count_balls(chart_img[:800]).values()), "· หลังแก้ด้วยเมทริกซ์ 3×3", sum(count_balls(fixed[:800]).values()))
show([chart_img[600:1110, 300:1012], fixed[600:1110, 300:1012]], ["game0_chart.png (ส่วนล่าง มีแผ่นสี)", "หลังแก้ด้วยเมทริกซ์ 3×3"], size=5)
""")

# ------------------------------------------------------------------ 19
md(r"""
## 19 · ข้อจำกัดของสีอย่างเดียว

โค้ดชุดเดียว (ช่วง HSV ตายตัว + ยอดของ distance transform) กับภาพ 5 ภาพที่ลูกบอลเท่าเดิมแต่แสงต่างกัน
""")
code(r"""
window = 61                                                # ลองเปลี่ยน: แก้ช่วง Hue ใน RANGES (cell แรก) ให้นับ game0_warm.jpg ถูก แล้วดูว่าภาพเดิมยังถูกไหม
for name in ["game0.jpg", "game0_dim.jpg", "game0_warm.jpg", "game0_shadow.jpg", "game0_spot.jpg"]:
    img = cv2.imread((IMG if name == "game0.jpg" else DATA) + name)[:800]
    c = count_balls(img, window)
    print(f"{name:18s} นับได้ {sum(c.values()):3d} / 150   {'ตรงเฉลยทุกสี' if c == ANSWER else c}")
""")

# ------------------------------------------------------------------ 20
md(r"""
## 20 · log-chromaticity และค่าขาวเฉพาะบริเวณ

log ของอัตราส่วนระหว่างช่องสีไม่เปลี่ยนตามความสว่าง · สีของแสงทำให้ค่าเลื่อนด้วยเวกเตอร์คงที่ ซึ่งลบได้ด้วยการหารค่าขาวเฉพาะบริเวณ
""")
code(r"""
CH = "../02_lab/challenge/"

def log_chroma(bgr, divide_white=False, window=121):
    img = (cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) + 1) / 256
    if divide_white:                                       # ค่าขาวเฉพาะบริเวณ = ค่าสูงสุดในหน้าต่าง แล้วเบลอ (แยกช่องสี)
        white = np.dstack([cv2.GaussianBlur(cv2.dilate(img[..., c], np.ones((window, window), np.uint8)), (0, 0), 30) for c in range(3)])
        img = np.clip(img / white, 1 / 255, 1)
    log = np.log(img)
    return np.dstack([log[..., 0] - log[..., 1], log[..., 2] - log[..., 1]])

cast = np.array([0.55, 0.85, 1.0])                         # ลองเปลี่ยน: สีของแสง (B, G, R) เช่น [1.0, 0.85, 0.5] หรือ [0.35, 0.35, 0.35]
lit = np.clip(panel * cast, 0, 255).astype(np.uint8)
y, x = 50, 177                                             # ลูกบอลสีน้ำเงิน
for name, im in [("ภาพเดิม", panel), ("ใต้แสงที่กำหนด", lit)]:
    print(f"{name:14s} BGR {cv2.GaussianBlur(im, (5, 5), 0)[y, x]}  log-chromaticity {log_chroma(im)[y, x].round(3)}  หลังหารค่าขาว {log_chroma(im, True)[y, x].round(3)}")
print("ค่าที่ควรเลื่อนตามทฤษฎี: log(eB/eG) =", round(float(np.log(cast[0] / cast[1])), 3), " log(eR/eG) =", round(float(np.log(cast[2] / cast[1])), 3))
""")

# ------------------------------------------------------------------ 21
md(r"""
## 21 · logistic regression, ต้นไม้ตัดสินใจ, ensemble และ gradient boosting

ฝึกด้วยพิกเซลบนเส้นที่ลากกำกับของหัวข้อ 11 (1% ของภาพ) แล้ววัดกับเฉลยทั้งภาพ · ดูว่า accuracy บนเส้นกับ mIoU จริงไปด้วยกันหรือไม่
""")
code(r"""
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree

Xs = lab8[ys, xs]                                          # พิกเซลบนเส้น 17 เส้น (feature = L, a, b)
def miou_of(m):
    p = m.predict(lab8.reshape(-1, 3)).reshape(truth.shape)
    return np.mean([((p == k) & (truth == k)).sum() / ((p == k) | (truth == k)).sum() for k in range(6)])

depth = 3                                                  # ลองเปลี่ยน: 1, 2, 4, 6, None (ไม่จำกัด)
tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xs, labels)
print(f"ต้นไม้ลึก {tree.get_depth()} มี {tree.get_n_leaves()} ใบ: accuracy บนเส้น {tree.score(Xs, labels):.3f} · mIoU ทั้งภาพ {miou_of(tree):.3f}")
for name, m in {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                "ExtraTrees 200 ต้น": ExtraTreesClassifier(200, random_state=0),
                "HistGradientBoosting": HistGradientBoostingClassifier(random_state=0)}.items():
    m.fit(Xs, labels)
    print(f"{name:22s} accuracy บนเส้น {m.score(Xs, labels):.3f} · mIoU ทั้งภาพ {miou_of(m):.3f}")
plt.figure(figsize=(13, 5)); plot_tree(tree, feature_names=["L", "a", "b"], class_names=CLASSES, filled=True, fontsize=7); plt.show()
""")

# ------------------------------------------------------------------ 22
md(r"""
## 22 · ข้อมูลฝึกสังเคราะห์, domain randomisation และช่องว่าง sim-to-real

ฝึก ExtraTrees ด้วยฉากสังเคราะห์ (`../02_lab/data/synth`) แล้วนับลูกบอลในภาพจริงที่โมเดลไม่เคยเห็น · feature 15 ค่าและตัวนับนำมาจากสคริปต์ของขั้นที่ 11 ใน `../02_lab/code_reference` (โค้ดที่ผู้ช่วย AI เขียนเมื่อทำตามพรอมต์ของ LAB)
(ถ้ายังไม่มีข้อมูล ให้รัน `../02_lab/tools/make_synth.py` ก่อน)
""")
code(r"""
import sys
sys.dont_write_bytecode = True                             # ไม่ทิ้ง __pycache__ ไว้ในโฟลเดอร์ของ LAB
sys.path.insert(0, "../02_lab/code_reference")
import synth_train as st                                   # sample_scenes(), load_real_panels(), predict_class_map(), count_class_map()

kind = "full"                                              # ลองเปลี่ยน: "plain" (ไม่สุ่มแสง) หรือ "bright" (สุ่มเฉพาะความสว่าง)
X_syn, y_syn, _ = st.sample_scenes(st.TRAIN_SCENES, seed=0, n_per_scene=2000, variant=kind)    # 32 ฉาก × 2,000 พิกเซล
X_hold, y_hold, _ = st.sample_scenes(st.VAL_SCENES, seed=1, n_per_scene=2000, variant=kind)    # ฉาก 32-39 กันไว้ทั้งฉาก
et = ExtraTreesClassifier(100, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X_syn, y_syn)
print(f"ฝึกด้วยชุด {kind}: {len(y_syn):,} พิกเซล · accuracy บนฉากที่กันไว้ (ชุดเดียวกัน) {et.score(X_hold, y_hold):.4f}")
for name, (panel, feats) in st.load_real_panels().items():  # ภาพจริง 6 ภาพ: แผงลูกบอล 800 แถวบน และ feature 15 ค่าของทุกพิกเซล
    counts, _ = st.count_class_map(st.predict_class_map(et, feats))
    print(f"  {name:22s} นับได้ {sum(counts.values()):3d}  {'ตรงเฉลยทุกสี' if counts == ANSWER else {k: v for k, v in counts.items() if v != ANSWER[k]}}")
show([cv2.imread("../02_lab/data/synth_preview.jpg")], ["ฉากสังเคราะห์ 3 ฉาก: plain · bright · full · ป้าย"], size=11)
""")

# ------------------------------------------------------------------ 23
md(r"""
## 23 · learning curve และการกันข้อมูลทั้งกลุ่ม

จำนวนพิกเซลรวมเท่ากันทุกครั้ง แต่มาจากจำนวนฉากไม่เท่ากัน · เทียบคะแนนของชุดฝึกกับฉากที่กันไว้ทั้งฉาก
""")
code(r"""
total = 8000                                               # ลองเปลี่ยน: 800 หรือ 32000 (จำนวนพิกเซลฝึกรวม)
X_hold, y_hold, _ = st.sample_scenes(st.VAL_SCENES, seed=1, n_per_scene=2000)
for n_scenes in [1, 2, 4, 8, 16, 32]:
    X_tr, y_tr, _ = st.sample_scenes(st.TRAIN_SCENES[:n_scenes], seed=0, n_per_scene=total // n_scenes)
    m = ExtraTreesClassifier(100, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
    print(f"{n_scenes:2d} ฉาก × {total // n_scenes:5d} พิกเซล: accuracy ชุดฝึก {m.score(X_tr, y_tr):.3f} · ฉากที่กันไว้ {m.score(X_hold, y_hold):.3f}")
""")

# ------------------------------------------------------------------ 24
md(r"""
## 24 · PCA และ LDA

แผ่นจุดของขั้นที่ 16: ตัวเลขมองไม่เห็นในภาพเทา · PCA (ไม่ใช้ป้าย) ให้แกนที่ข้อมูลกระจายมากที่สุดก่อน ซึ่งคือความสว่าง · แกนที่มีตัวเลขอยู่คือแกนถัดไป
""")
code(r"""
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

plate = cv2.imread(DATA + "plate.png")
dot_id = cv2.imread(DATA + "plate_dots.png", cv2.IMREAD_UNCHANGED).ravel()        # หมายเลขจุดของแต่ละพิกเซล (0 = พื้น)
figure = np.array([d["figure"] for d in json.load(open(DATA + "plate.json"))["dots"]])   # 1 = จุดอยู่ในตัวเลข
area = np.bincount(dot_id, minlength=len(figure) + 1)[1:]
dots = np.stack([np.bincount(dot_id, weights=plate[..., c].ravel() / 255, minlength=len(figure) + 1)[1:] / area for c in range(3)], axis=1)   # ค่าเฉลี่ย B, G, R ของแต่ละจุด

pca = PCA(3).fit(dots)
axis = 2                                                   # ลองเปลี่ยน: 1 หรือ 3 (แกนของ PCA ที่จะแสดงเป็นภาพ)
for i, (ratio, comp) in enumerate(zip(pca.explained_variance_ratio_, pca.components_), 1):
    auc = roc_auc_score(figure, pca.transform(dots)[:, i - 1])
    print(f"PCA แกน {i}: ความแปรปรวน {ratio:.1%} · ทิศ (B, G, R) {comp.round(2)} · AUC {max(auc, 1 - auc):.3f}")
lda = LinearDiscriminantAnalysis().fit(dots, figure)
print("LDA (ใช้ป้าย): ทิศ (B, G, R)", (lda.scalings_[:, 0] / np.linalg.norm(lda.scalings_[:, 0])).round(2))
comp_img = ((plate.reshape(-1, 3) / 255 - pca.mean_) @ pca.components_[axis - 1]).reshape(plate.shape[:2])
show([plate, cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), cv2.normalize(comp_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)], ["plate.png", "ภาพเทา", f"PCA แกน {axis}"], size=5)
""")

# ------------------------------------------------------------------ 25
md(r"""
## 25 · conformal prediction

โมเดลที่เห็นเฉพาะสีดิบ (feature กลุ่ม raw 6 ค่า) ไม่รู้สีของแสง · ให้ตอบเป็นเซตของคลาสที่ครอบคลุมคำตอบจริง 1 − α โดย calibrate กับฉากที่กันไว้ทั้งฉาก
""")
code(r"""
alpha = 0.05                                               # ลองเปลี่ยน: 0.2, 0.1, 0.01 (ยอมให้พลาดได้เท่าไร)
raw = list(range(6))                                       # คอลัมน์ของ feature กลุ่ม raw
X_fit, y_fit, _ = st.sample_scenes(list(range(24)), seed=0, n_per_scene=2000)           # ฝึก: ฉาก 0-23
X_cal, y_cal, _ = st.sample_scenes(list(range(24, 32)), seed=0, n_per_scene=2000)       # calibration: ฉาก 24-31 (ไม่ได้ใช้ฝึก)
X_new, y_new, _ = st.sample_scenes(list(range(32, 40)), seed=1, n_per_scene=2000)       # ทดสอบ: ฉาก 32-39
m = ExtraTreesClassifier(100, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X_fit[:, raw], y_fit)

scores = 1 - m.predict_proba(X_cal[:, raw])[np.arange(len(y_cal)), y_cal]          # คะแนนความไม่เข้ากันของคลาสจริง
n = len(scores)
q = np.quantile(scores, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")
sets = m.predict_proba(X_new[:, raw]) >= 1 - q
print(f"accuracy ของคำตอบเดี่ยว {m.score(X_new[:, raw], y_new):.3f}")
print(f"α = {alpha}: q = {q:.3f} · coverage {sets[np.arange(len(y_new)), y_new].mean():.3f} (เป้า {1 - alpha:.2f}) · ขนาดเซตเฉลี่ย {sets.sum(1).mean():.2f} · เซตว่าง {(sets.sum(1) == 0).mean():.1%}")
names7 = np.array(["bg"] + st.CLASS_NAMES[1:])
two = sets[sets.sum(1) == 2]
pairs, n_pairs = np.unique([" + ".join(names7[r]) for r in two], return_counts=True)
print("เซต 2 คลาสที่พบบ่อยที่สุด:", dict(sorted(zip(pairs.tolist(), n_pairs.tolist()), key=lambda kv: -kv[1])[:4]))
""")

# ------------------------------------------------------------------ 26
md(r"""
## 26 · วัดการแยก 2 กลุ่ม: ROC, precision–recall และข้อมูลที่ไม่สมดุล

ถาดลูกอมของขั้นที่ 17: เม็ดผิดสี 12 จาก 192 เม็ด · คะแนนความผิดปกติคือระยะ Mahalanobis จากสีของเม็ดปกติ · เลื่อนเกณฑ์แล้วดูว่า accuracy กับ F1 เล่าเรื่องต่างกันอย่างไร
""")
code(r"""
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import average_precision_score, f1_score
import tray_anomaly as ta                                  # find_pieces(): แยกเม็ดและคืนค่ากลางของ L*, a*, b* ของแต่ละเม็ด

tray_truth = json.load(open(DATA + "tray.json", encoding="utf-8"))                 # เฉลย: ตำแหน่ง ชนิด และ anomaly ของทุกเม็ด
X_norm = ta.find_pieces(cv2.imread(DATA + "tray_normal.png"), tray_truth["tray_normal.png"])["feature"]
tray_img = cv2.imread(DATA + "tray_test.png")
pieces = ta.find_pieces(tray_img, tray_truth["tray_test.png"])
X_tray, y_tray, kinds, xy = pieces["feature"], pieces["anomaly"], pieces["kind"], pieces["centroid"]
score = np.sqrt(EmpiricalCovariance().fit(X_norm).mahalanobis(X_tray))             # สูง = ผิดปกติ
print(f"เม็ดทั้งหมด {len(y_tray)} · ผิดสี {y_tray.sum()} · ทายว่าปกติทุกเม็ด: accuracy {(y_tray == 0).mean():.3f}  F1 0")
print(f"AUROC {roc_auc_score(y_tray, score):.3f} · average precision {average_precision_score(y_tray, score):.3f}")
threshold = 3.0                                            # ลองเปลี่ยน: 1.5, 2.0, 4.0 (จำนวนส่วนเบี่ยงเบนมาตรฐาน)
flag = score >= threshold
tp, fp, fn = (flag & (y_tray == 1)).sum(), (flag & (y_tray == 0)).sum(), (~flag & (y_tray == 1)).sum()
print(f"เกณฑ์ {threshold}: จับได้ {tp} เตือนผิด {fp} พลาด {fn} · precision {tp / max(tp + fp, 1):.2f} recall {tp / (tp + fn):.2f} F1 {f1_score(y_tray, flag):.3f} · accuracy {(flag == y_tray).mean():.3f}")
""")

# ------------------------------------------------------------------ 27
md(r"""
## 27 · anomaly detection ด้วยแบบจำลองของสีปกติ

สีปกติมี 2 เฉด · เทียบ Gaussian 1 ก้อน (ระยะ Mahalanobis) กับ Gaussian mixture ว่าจับเม็ดที่สีอยู่กึ่งกลางระหว่าง 2 เฉด (ชนิด between) ได้หรือไม่
""")
code(r"""
from sklearn.mixture import GaussianMixture

k = 2                                                      # ลองเปลี่ยน: 1 (เท่ากับ Gaussian ก้อนเดียว) หรือ 3
gmm = GaussianMixture(k, covariance_type="full", random_state=0).fit(X_norm)       # เรียนจากเม็ดปกติเท่านั้น
nll = -gmm.score_samples(X_tray)
print(f"Gaussian mixture {k} ก้อน: average precision {average_precision_score(y_tray, nll):.3f} · ระยะ Mahalanobis: {average_precision_score(y_tray, score):.3f}")
order = np.argsort(-nll)[:12]                              # 12 เม็ดที่คะแนนสูงที่สุด
print("12 อันดับแรกของ mixture:", [kinds[i] for i in order])
print("อันดับของเม็ดชนิด between (1 = ผิดปกติที่สุด): mixture", sorted((np.argsort(np.argsort(-nll)) + 1)[np.array(kinds) == "between"].tolist()),
      "· Mahalanobis", sorted((np.argsort(np.argsort(-score)) + 1)[np.array(kinds) == "between"].tolist()))
vis = tray_img.copy()
for i in order:
    cv2.circle(vis, (int(xy[i][0]), int(xy[i][1])), 24, (0, 255, 0) if y_tray[i] else (0, 220, 255), 3)
show([vis], ["tray_test.png: 12 เม็ดที่ mixture ให้คะแนนสูงสุด (เขียว = ผิดสีจริง · เหลือง = เม็ดปกติ)"], size=9)
""")

md(r"""
---
จบ notebook ทฤษฎี · ต่อไปเปิด `../02_lab/README.md` แล้วเริ่มขั้นที่ 1 ของ LAB
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
t0 = time.time()
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": TH}})
out = os.path.join(TH, "theory.ipynb")
nbf.write(nb, out)
print("wrote", os.path.normpath(out), "cells:", len(cells), f"executed in {time.time() - t0:.0f} s")

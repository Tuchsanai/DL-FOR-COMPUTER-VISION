#!/usr/bin/env python3
"""สร้าง theory.ipynb ของ LAB 3 (sample code สั้น ๆ ของทฤษฎีข้อ 1-25) แล้วรันทุก cell

  python tools/make_theory_notebook.py     # รันใน container ที่โฟลเดอร์ week02/lab3_shape/01_theory (ต้องรัน 02_lab/tools/make_data.py ก่อน)
"""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..")
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# LAB 3 · Notebook ทฤษฎี: threshold ขอบ รูปทรง และ machine learning ด้วย scikit-learn

รันทีละ cell จากบนลงล่าง (Shift + Enter) · ทุกหัวข้อมีบรรทัด `# ลองเปลี่ยน` ให้แก้ค่าแล้วรันซ้ำเพื่อดูว่าผลเปลี่ยนอย่างไร
เลขข้อตรงกับหัวข้อใน `README.md` ของโฟลเดอร์นี้ · ข้อ 1–12 เป็นวิธีดั้งเดิม ข้อ 13–25 เป็น machine learning · ทำ notebook นี้ให้จบก่อนวางพรอมต์ของ LAB
""")

code("""
import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Loma", "DejaVu Sans"]   # ฟอนต์ที่มีอักษรไทย (มีอยู่ใน container)
IMG = "../../../images/"                                   # โฟลเดอร์ภาพของรีโป
print("OpenCV", cv2.__version__)

page = cv2.imread("../02_lab/data/page_shaded.png", cv2.IMREAD_GRAYSCALE)      # หน้ากระดาษที่แสงไม่สม่ำเสมอ
gt = cv2.imread("../02_lab/data/page_gt.png", cv2.IMREAD_GRAYSCALE)            # เฉลย: ตัวหนังสือ 0 กระดาษ 255
TEXT = gt == 0


def iou(text_mask):
    \"\"\"IoU ของพิกเซลตัวหนังสือ (text_mask เป็น True ที่ตัวหนังสือ) เทียบกับเฉลย\"\"\"
    return (text_mask & TEXT).sum() / (text_mask | TEXT).sum()


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def show(images, titles, size=4.2):
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size * 0.8))
    for a, im, t in zip(np.atleast_1d(ax), images, titles):
        a.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap="gray")
        a.set_title(t, fontsize=10); a.axis("off")
    plt.show()
""")

md("""
## 1 · Global threshold และ Otsu

threshold ค่าเดียวทั้งภาพ: พิกเซลที่สว่างกว่าค่านี้เป็นขาว ที่เหลือเป็นดำ · Otsu เลือกค่านี้ให้เองจาก histogram
ใช้ได้เมื่อ histogram มี 2 ยอดที่แยกกัน · ถ้าแสงไม่เท่ากันทั้งภาพ กระดาษในมุมมืดจะมืดกว่าตัวหนังสือในมุมสว่าง ไม่มีค่าเดียวที่แบ่งได้ถูก
""")
code("""
T = 127                                                    # ลองเปลี่ยน: 60, 100, 127, 180
_, fixed = cv2.threshold(page, T, 255, cv2.THRESH_BINARY)
t_otsu, otsu = cv2.threshold(page, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"global {T}: IoU = {iou(fixed == 0):.3f}    Otsu เลือก {t_otsu:.0f}: IoU = {iou(otsu == 0):.3f}")
print("ค่าเฉลี่ยของกระดาษ: มุมซ้ายบน", int(page[:40, :40].mean()), " มุมขวาล่าง", int(page[-40:, -40:].mean()))
show([page, fixed, otsu], ["page_shaded.png", f"global {T}", f"Otsu ({t_otsu:.0f})"])
""")

md("""
## 2 · Adaptive threshold

threshold ของแต่ละพิกเซล = ค่าเฉลี่ยถ่วงน้ำหนักของบริเวณรอบ ๆ (ขนาด `blockSize`) ลบด้วยค่าคงที่ `C`
`C` คือระยะเผื่อ: พิกเซลต้องมืดกว่าค่าเฉลี่ยรอบข้างอย่างน้อย `C` จึงนับเป็นตัวหนังสือ · `C` น้อยกว่าความแรงของ noise พื้นกระดาษจะเป็นจุดดำ
""")
code("""
block, C = 31, 20                                          # ลองเปลี่ยน: C เป็น 2, 10, 20 · block เป็น 11, 31, 101 (ต้องเป็นเลขคี่)
adaptive = cv2.adaptiveThreshold(page, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)
n = cv2.connectedComponents(255 - adaptive)[0] - 1
print(f"blockSize {block}, C {C}: IoU = {iou(adaptive == 0):.3f}   จำนวนชิ้นสีดำ = {n:,}  (เฉลยมี {cv2.connectedComponents(255 - gt)[0] - 1})")
show([page, adaptive], ["page_shaded.png", f"adaptive {block}, {C}"], size=6)
""")

md("""
## 3 · Morphology กับความหนาของเส้น และการกรองด้วยพื้นที่

opening ลบทุกอย่างที่ **แคบกว่า kernel** ไม่ว่าจะเป็น noise หรือเส้นของตัวหนังสือ · ต้องรู้ความหนาของเส้นก่อนเลือกขนาด kernel
อีกวิธี: ลบ connected components ที่ **พื้นที่** น้อยกว่าเกณฑ์ ซึ่งไม่แตะรูปร่างของชิ้นที่เหลือเลย
""")
code("""
raw = cv2.adaptiveThreshold(page, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)   # ตัวหนังสือเป็นสีขาว มีจุดขาวเล็ก ๆ จำนวนมาก
stroke = 2 * cv2.distanceTransform((TEXT * 255).astype(np.uint8), cv2.DIST_L2, 5).max()
print(f"ความหนาสูงสุดของเส้นตัวหนังสือในเฉลย ≈ {stroke:.1f} พิกเซล")

k = 3                                                      # ลองเปลี่ยน: 2, 3, 5
opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, ellipse(k))

min_area = 15                                              # ลองเปลี่ยน: 3, 15, 60, 200
n, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
filtered = np.isin(labels, big).astype(np.uint8) * 255

for name, m in [("ก่อนทำความสะอาด", raw), (f"opening {k}", opened), (f"ลบชิ้นที่เล็กกว่า {min_area}", filtered)]:
    print(f"{name:26s} IoU = {iou(m > 0):.3f}   จำนวนชิ้น = {cv2.connectedComponents(m)[0] - 1:,}")
z = (slice(20, 140), slice(30, 330))
show([255 - raw[z], 255 - opened[z], 255 - filtered[z]], ["ก่อนทำความสะอาด", f"opening {k}", f"ลบชิ้นที่เล็กกว่า {min_area} พิกเซล"], size=5)
""")

md("""
## 4 · Canny

Canny ทำ 4 ขั้น: เบลอ → หาขนาดและทิศของ gradient → เก็บเฉพาะยอดของ gradient ให้ขอบบาง 1 พิกเซล → hysteresis ด้วย threshold 2 ค่า
พิกเซลที่ gradient สูงกว่า **threshold สูง** เป็นขอบแน่นอน · พิกเซลที่อยู่ระหว่าง 2 ค่าเป็นขอบก็ต่อเมื่อ **ต่อกับขอบแน่นอน**
""")
code("""
egg = cv2.imread(IMG + "cegg.jpg")
gray = cv2.bilateralFilter(cv2.cvtColor(egg, cv2.COLOR_BGR2GRAY), 9, 50, 50)
low, high = 50, 150                                        # ลองเปลี่ยน: (20, 60), (50, 150), (100, 200), (20, 200)
edges = cv2.Canny(gray, low, high)
print(f"Canny {low}, {high}: จำนวนพิกเซลขอบ = {int((edges > 0).sum())}   ค่าที่มีในผลลัพธ์ = {np.unique(edges)}")
show([egg, edges], ["cegg.jpg", f"Canny {low}, {high}"], size=6)
""")

md("""
## 5 · Contour และ hierarchy

contour คือลำดับของจุดที่เป็นเส้นขอบของบริเวณสีขาวในภาพขาวดำ · `RETR_EXTERNAL` คืนเฉพาะชั้นนอกสุด · `RETR_TREE` คืนทุกชั้นพร้อมความสัมพันธ์
`hierarchy[i] = [ถัดไป, ก่อนหน้า, ลูกตัวแรก, พ่อ]` · ค่า −1 แปลว่าไม่มี
""")
code("""
house = cv2.imread(IMG + "house.jpg")
_, binary = cv2.threshold(cv2.cvtColor(house, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # เส้นเป็นสีขาว
mode = cv2.RETR_TREE                                       # ลองเปลี่ยน: cv2.RETR_EXTERNAL, cv2.RETR_LIST
contours, hierarchy = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)
print("จำนวน contour:", len(contours), "  shape ของ hierarchy:", hierarchy.shape)
for i, c in enumerate(contours):
    print(f"  #{i}: พื้นที่ {cv2.contourArea(c):9.0f}   จำนวนจุด {len(c):4d}   hierarchy {hierarchy.reshape(-1, 4)[i]}")
drawn = house.copy()
cv2.drawContours(drawn, contours, -1, (0, 0, 255), 4)
show([binary, drawn], ["ภาพขาวดำ (เส้นเป็นสีขาว)", "contour ที่หาได้"], size=5)
""")

md("""
## 6 · วัดรูปทรง: พื้นที่ เส้นรอบรูป moments circularity และ approxPolyDP

`circularity = 4π × พื้นที่ ÷ เส้นรอบรูป²` เท่ากับ 1 สำหรับวงกลม และ π/4 ≈ 0.785 สำหรับสี่เหลี่ยมจัตุรัส
`approxPolyDP(contour, epsilon, True)` ลดจุดของ contour ให้เหลือรูปหลายเหลี่ยมที่ห่างจากเส้นเดิมไม่เกิน epsilon
""")
code("""
shapes = cv2.imread(IMG + "bunchofshapes.jpg")
channel = cv2.cvtColor(shapes, cv2.COLOR_BGR2HSV)[..., 1]            # ช่อง S    ลองเปลี่ยน: cv2.cvtColor(shapes, cv2.COLOR_BGR2GRAY) แล้วใช้ THRESH_BINARY_INV
_, binary = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted([c for c in contours if cv2.contourArea(c) > 100], key=lambda c: cv2.boundingRect(c)[0])

eps = 0.02                                                 # ลองเปลี่ยน: 0.005, 0.02, 0.15
print("จำนวนรูปทรงที่หาเจอ:", len(contours))
for i, c in enumerate(contours):
    area, perimeter = cv2.contourArea(c), cv2.arcLength(c, True)
    m = cv2.moments(c)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    corners = len(cv2.approxPolyDP(c, eps * perimeter, True))
    print(f"  #{i}: พื้นที่ {area:8.0f}  เส้นรอบรูป {perimeter:7.1f}  ศูนย์กลาง ({cx:6.1f}, {cy:5.1f})  circularity {4 * np.pi * area / perimeter ** 2:.3f}  จำนวนมุม {corners}")
""")

md("""
## 7 · Convex hull, solidity และ convexity defects

convex hull คือรูปหลายเหลี่ยมนูนที่เล็กที่สุดที่ครอบ contour · `solidity = พื้นที่ contour ÷ พื้นที่ hull`
convexity defect คือส่วนที่ contour เว้าเข้าจาก hull แต่ละตัวมีจุดเริ่ม จุดจบ จุดลึกสุด และความลึก (ค่าที่ได้ต้องหาร 256)
""")
code("""
hand = cv2.imread(IMG + "hand.jpg")
_, binary = cv2.threshold(cv2.cvtColor(hand, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
c = max(contours, key=cv2.contourArea)
hull_points = cv2.convexHull(c)
print(f"solidity = {cv2.contourArea(c) / cv2.contourArea(hull_points):.3f}")

hull_index = cv2.convexHull(c, returnPoints=False)         # convexityDefects ต้องการ hull แบบดัชนี
defects = cv2.convexityDefects(c, hull_index).reshape(-1, 4)          # reshape: OpenCV 4 คืน (N, 1, 4) ส่วน OpenCV 5 คืน (N, 4)
pts = c.reshape(-1, 2)
min_depth = 10                                             # ลองเปลี่ยน: 2, 10, 30
valleys = 0
for start, end, far, d in defects:
    depth = d / 256.0
    if depth < min_depth:
        continue
    a, b, base = np.linalg.norm(pts[start] - pts[far]), np.linalg.norm(pts[end] - pts[far]), np.linalg.norm(pts[start] - pts[end])
    angle = np.degrees(np.arccos((a * a + b * b - base * base) / (2 * a * b)))      # กฎของโคไซน์
    valleys += angle < 90
    print(f"  defect ลึก {depth:6.1f} พิกเซล   มุมที่จุดลึกสุด {angle:5.1f} องศา   {'ร่องนิ้ว' if angle < 90 else ''}")
print("จำนวนนิ้ว =", valleys + 1)
""")

md("""
## 8 · Distance transform

ค่าของแต่ละพิกเซลสีขาว = ระยะทางไปยังพิกเซลสีดำที่ใกล้ที่สุด · จุดกลางของวัตถุกลมมีค่าเท่ากับรัศมี
""")
code("""
coins = cv2.imread("../02_lab/challenge/coins.jpg")
gray = cv2.GaussianBlur(cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY), (5, 5), 0)
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(9)), cv2.MORPH_OPEN, ellipse(15))
dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
print(f"จำนวนชิ้นของ mask = {cv2.connectedComponents(mask)[0] - 1} (ในภาพมี 23 เหรียญ)   ค่าสูงสุดของ distance transform = {dist.max():.1f} พิกเซล")

row = 330                                                  # ลองเปลี่ยน: แถวอื่นที่ตัดผ่านเหรียญที่ติดกัน เช่น 150, 560, 1060
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(cv2.cvtColor(coins, cv2.COLOR_BGR2RGB)); ax[0].axhline(row, color="yellow"); ax[0].axis("off"); ax[0].set_title("coins.jpg")
ax[1].imshow(dist, cmap="magma"); ax[1].axhline(row, color="white", lw=0.8); ax[1].axis("off"); ax[1].set_title("distance transform")
ax[2].plot(dist[row]); ax[2].set_xlabel("คอลัมน์"); ax[2].set_ylabel("ระยะทาง"); ax[2].set_title(f"ค่าตามแถว {row}")
plt.show()
""")

md("""
## 9 · หาจุดกลางของวัตถุที่ติดกันจากยอดของ distance transform

erosion ใช้ขนาด kernel เดียวกับทุกวัตถุ: เหรียญเล็กหายก่อนที่เหรียญใหญ่จะแยกจากกัน
ยอดเฉพาะที่ (local maximum) ของ distance transform มี 1 ยอดต่อ 1 เหรียญ ไม่ว่าเหรียญจะขนาดเท่าไร และค่าที่ยอดคือรัศมี
""")
code("""
print("นับด้วย erosion:", {k: cv2.connectedComponents(cv2.erode(mask, ellipse(k)))[0] - 1 for k in (15, 45, 75, 105, 165)})

window = 41                                                # ลองเปลี่ยน: 41, 151, 301 (ขนาดของบริเวณที่ใช้ตัดสินว่าเป็นยอด)
smooth = cv2.GaussianBlur(dist, (0, 0), 3)
is_peak = (smooth >= cv2.dilate(smooth, ellipse(window)) - 1e-6) & (dist > 30)
n, _, _, centers = cv2.connectedComponentsWithStats(cv2.dilate(is_peak.astype(np.uint8), np.ones((9, 9), np.uint8)))
radii = sorted(round(float(dist[int(y), int(x)])) for x, y in centers[1:])
print(f"จำนวนยอด = {n - 1}   รัศมี = {radii}")

out = coins.copy()
for x, y in centers[1:]:
    cv2.circle(out, (int(x), int(y)), int(dist[int(y), int(x)]), (0, 255, 0), 4)
    cv2.circle(out, (int(x), int(y)), 7, (0, 0, 255), -1)
show([out], ["ยอดของ distance transform (จุดแดง) และวงกลมรัศมีเท่ากับค่าที่ยอด"], size=7)
""")

md("""
## 10 · Hough transform

ทุกจุดขอบ "โหวต" ให้รูปทรงทุกรูปที่ผ่านตัวมันได้ · รูปทรงที่ได้คะแนนโหวตมากที่สุดคือรูปทรงที่มีอยู่จริงในภาพ
`param2` ของ `cv2.HoughCircles` คือคะแนนโหวตขั้นต่ำของจุดศูนย์กลาง
""")
code("""
param2 = 60                                                # ลองเปลี่ยน: 20, 40, 60 (คะแนนโหวตขั้นต่ำ)
g7 = cv2.medianBlur(cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY), 7)
hc = cv2.HoughCircles(g7, cv2.HOUGH_GRADIENT, dp=1.5, minDist=80, param1=150, param2=param2, minRadius=35, maxRadius=130)
hc = np.zeros((0, 3)) if hc is None else hc.reshape(-1, 3)
print(f"param2 = {param2}: พบ {len(hc)} วง (ในภาพมี 23 เหรียญ)")
out = coins.copy()
for x, y, r in hc:
    cv2.circle(out, (int(x), int(y)), int(r), (255, 0, 255), 5)
show([out], [f"HoughCircles param2 = {param2}"], size=7)
""")

md("""
## 11 · Marker-based watershed

มอง −distance เป็นภูมิประเทศ: จุดกลางของเหรียญคือก้นแอ่ง · ปล่อยน้ำจาก marker (ยอดของข้อ 9) ให้ท่วมขึ้นพร้อมกัน เส้นที่น้ำจาก 2 แอ่งมาชนกันคือรอยต่อของเหรียญ
""")
code("""
from skimage.segmentation import watershed

n_mark, markers = cv2.connectedComponents(cv2.dilate(is_peak.astype(np.uint8), np.ones((9, 9), np.uint8)))
labels = watershed(-dist, markers, mask=mask > 0)          # ลองเปลี่ยน: -dist เป็น dist (ท่วมจากขอบเข้าหากลาง) แล้วดูว่าเส้นแบ่งไปอยู่ที่ไหน
areas = np.bincount(labels.ravel())[1:]
print(f"marker {n_mark - 1} จุด → {labels.max()} ชิ้น · รัศมีจากพื้นที่ (พิกเซล): {sorted(np.sqrt(areas / np.pi).round().astype(int).tolist())}")
palette = np.vstack([[0, 0, 0], np.random.default_rng(3).integers(60, 255, (labels.max(), 3))]).astype(np.uint8)
show([mask, palette[labels]], ["mask: เหรียญที่ติดกันเป็นชิ้นเดียว", "watershed: 1 สีต่อ 1 เหรียญ"], size=6)
""")

md("""
## 12 · เส้นแบ่งเฉพาะที่จากสถิติของหน้าต่าง: Niblack และ Sauvola

ทั้งสองวิธีใช้ค่าเฉลี่ย m และส่วนเบี่ยงเบนมาตรฐาน s ของหน้าต่างรอบพิกเซล · Niblack: T = m − k·s · Sauvola: T = m·(1 + k·(s/R − 1))
""")
code("""
from skimage.filters import threshold_niblack, threshold_sauvola

hard = cv2.imread("../02_lab/data/page_hard.png", cv2.IMREAD_GRAYSCALE)        # หน้าที่มีเงาขอบคม
hard_text = cv2.imread("../02_lab/data/page_hard_gt.png", cv2.IMREAD_GRAYSCALE) == 0
window, k = 31, 0.2                                        # ลองเปลี่ยน: window 15, 61 · k 0.1, 0.4
results = {"adaptive 31/20": cv2.adaptiveThreshold(hard, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 20) == 0,
           "Niblack": hard < threshold_niblack(hard, window_size=window, k=k),
           "Sauvola": hard < threshold_sauvola(hard, window_size=window, k=k)}
for name, ink in results.items():
    print(f"{name:15s} IoU = {(ink & hard_text).sum() / (ink | hard_text).sum():.4f}   พิกเซลกระดาษที่ถูกตัดสินเป็นหมึก = {(ink & ~hard_text).sum()}")
show([hard] + [~v for v in results.values()], ["page_hard.png"] + list(results), size=4.5)
""")

md("""
## 13 · Feature และ label

machine learning ไม่ได้รับภาพโดยตรง แต่รับตาราง: 1 แถว = 1 ตัวอย่าง (พิกเซล วัตถุ หรือแพตช์) · 1 คอลัมน์ = 1 feature · และ label ที่เป็นคำตอบของแต่ละแถว
""")
code("""
train_img = cv2.imread("../02_lab/data/train_pages/train_6.png", cv2.IMREAD_GRAYSCALE)
train_text = cv2.imread("../02_lab/data/train_pages/train_6_gt.png", cv2.IMREAD_GRAYSCALE) == 0


def pixel_features(gray, w=31):                            # ลองเปลี่ยน: w = 15 หรือ 61
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (w, w))
    std = np.sqrt(np.maximum(cv2.blur(g * g, (w, w)) - mean * mean, 0))
    return np.stack([g, g - mean, std], axis=-1).reshape(-1, 3)      # 3 feature ต่อพิกเซล: ค่าเทา · ค่าเทาลบค่าเฉลี่ย · std


X = pixel_features(train_img); y = train_text.ravel()
print("ตาราง feature:", X.shape, "(แถว = พิกเซล · คอลัมน์ = feature)   label: ตัวหนังสือ", int(y.sum()), "พิกเซล · กระดาษ", int((~y).sum()), "พิกเซล")
print("ค่าเทาของหมึก สูงสุด", X[y, 0].max(), "· ค่าเทาของกระดาษ ต่ำสุด", X[~y, 0].min(), "→ ซ้อนกัน เส้นแบ่งเดียวบนค่าเทาแยกไม่ได้")
pick = np.random.default_rng(0).choice(len(y), 4000, replace=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].scatter(X[pick, 0], np.zeros(4000) + y[pick], c=y[pick], cmap="coolwarm", s=4); ax[0].set_xlabel("ค่าเทา"); ax[0].set_yticks([0, 1], ["กระดาษ", "หมึก"])
ax[1].scatter(X[pick, 1], X[pick, 2], c=y[pick], cmap="coolwarm", s=4); ax[1].set_xlabel("ค่าเทา − ค่าเฉลี่ยในหน้าต่าง"); ax[1].set_ylabel("std ในหน้าต่าง")
plt.show()
""")

md("""
## 14 · แบ่งข้อมูล: train / validation / test · cross-validation · overfitting

วัดผลบนข้อมูลที่โมเดลเคยเห็นไม่ได้บอกอะไร · cross-validation แบ่งชุดฝึกเป็น k พับ ผลัดกันเป็นชุดตรวจ · ชุดทดสอบเก็บไว้ใช้ครั้งเดียวตอนจบ
""")
code("""
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

glyphs = np.load("../02_lab/data/glyphs.npz")
Xg = glyphs["X"].reshape(len(glyphs["X"]), -1) / 255.0     # feature แบบง่ายที่สุด: ค่าพิกเซล 32x32 = 1024 ตัว
yg = glyphs["y"]
max_depth = 25                                             # ลองเปลี่ยน: 3, 8, 25 (ความซับซ้อนของโมเดล)
tree = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
cv_acc = cross_val_score(tree, Xg, yg, cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=5)
train_acc = tree.fit(Xg, yg).score(Xg, yg)
print(f"max_depth = {max_depth}: accuracy บนชุดฝึก = {train_acc:.3f}   cross-validation 5 พับ = {cv_acc.mean():.3f} (แต่ละพับ {cv_acc.round(3)})")
""")

md("""
## 15 · วัดผล: confusion matrix, precision, recall, F1 และ PR curve

เมื่อคลาสที่สนใจมีน้อย (รอยร้าว 4.8% ของแพตช์) accuracy ใช้ไม่ได้ · precision = ที่ทายว่าใช่ ถูกกี่ส่วน · recall = ของจริงทั้งหมด หาเจอกี่ส่วน
""")
code("""
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


def crack_patches(name, p=16):
    \"\"\"คะแนนอย่างง่ายของแพตช์ p x p = std ของภาพที่ลบพื้นหลังแล้ว · label = มีพิกเซลรอยร้าวอย่างน้อย 3 พิกเซล\"\"\"
    g = cv2.imread(f"../02_lab/data/crack/{name}.png", cv2.IMREAD_GRAYSCALE).astype(np.float32)
    flat = g - cv2.GaussianBlur(g, (0, 0), 8)
    truth = cv2.imread(f"../02_lab/data/crack/{name}_gt.png", cv2.IMREAD_GRAYSCALE)
    blocks = lambda a: a.reshape(512 // p, p, 512 // p, p).swapaxes(1, 2).reshape(-1, p * p)
    return blocks(flat).std(axis=1), ((blocks(truth) > 0).sum(axis=1) >= 3 if truth is not None else None)


score, label = map(np.concatenate, zip(*[crack_patches(f"test_{k}") for k in range(1, 5)]))
threshold = 5.0                                            # ลองเปลี่ยน: 4.5, 5.0, 6.0 (เลื่อนแล้ว precision กับ recall สวนทางกัน)
pred = score >= threshold
(tn, fp), (fn, tp) = confusion_matrix(label, pred)
print(f"แพตช์ {len(label)} · รอยร้าว {label.sum()} ({label.mean() * 100:.1f}%)   ทายว่าปกติทั้งหมดได้ accuracy {1 - label.mean():.3f}")
print(f"threshold {threshold}: TP {tp} FP {fp} FN {fn} TN {tn} → precision {tp / max(tp + fp, 1):.3f}  recall {tp / (tp + fn):.3f}  F1 {2 * tp / (2 * tp + fp + fn):.3f}")
P, R, _ = precision_recall_curve(label, score)
plt.figure(figsize=(4.5, 3.6)); plt.plot(R, P); plt.xlabel("recall"); plt.ylabel("precision")
plt.title(f"PR curve ของ feature เดี่ยว std · AP = {average_precision_score(label, score):.3f}"); plt.grid(alpha=0.3); plt.show()
""")

md("""
## 16 · kNN และ logistic regression

kNN ไม่มีการฝึก: ทายตามเพื่อนบ้านที่ใกล้ที่สุด k ตัว · logistic regression หาเส้นแบ่งตรงเส้นเดียวต่อคลาส · ทั้งคู่ต้องมาตรฐาน feature ก่อน (StandardScaler)
""")
code("""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

shapes_npz = np.load("../02_lab/data/shapes.npz")
CLASSES = [str(c) for c in shapes_npz["classes"]]


def contour_of(binary):
    cs, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea)


def geom_features(binary):
    \"\"\"circularity · solidity · extent · aspect · จำนวนมุม\"\"\"
    c = contour_of(binary)
    area, peri = cv2.contourArea(c), cv2.arcLength(c, True)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return [4 * np.pi * area / peri ** 2, area / cv2.contourArea(cv2.convexHull(c)), area / (w * h), max(w, h) / min(w, h),
            len(cv2.approxPolyDP(c, 0.02 * peri, True))]


G_train = np.array([geom_features(im) for im in shapes_npz["X_train"]]); ys_train = shapes_npz["y_train"]
G_test = np.array([geom_features(im) for im in shapes_npz["X_test"]]); ys_test = shapes_npz["y_test"]
G_rough = np.array([geom_features(im) for im in shapes_npz["X_rough"]]); ys_rough = shapes_npz["y_rough"]
k = 5                                                      # ลองเปลี่ยน: 1, 5, 51
for name, model in (("kNN", KNeighborsClassifier(k)), ("logistic regression", LogisticRegression(max_iter=2000))):
    clf = make_pipeline(StandardScaler(), model).fit(G_train[:, :2], ys_train)                 # ใช้ 2 feature แรก: circularity กับ solidity
    print(f"{name:20s} 2 feature: train {clf.score(G_train[:, :2], ys_train):.3f} · test {clf.score(G_test[:, :2], ys_test):.3f} · rough {clf.score(G_rough[:, :2], ys_rough):.3f}")
""")

md("""
## 17 · Decision tree, random forest และ gradient boosting

ต้นไม้ถามคำถามทีละข้อ (feature นี้มากกว่าค่านี้ไหม) · random forest คือต้นไม้หลายต้นที่ฝึกจากข้อมูลและ feature ที่สุ่มต่างกันแล้วโหวต · ไม่ต้องมาตรฐาน feature
""")
code("""
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(G_train, ys_train)      # ลองเปลี่ยน: max_depth 1, 3, None
print(export_text(tree, feature_names=["circularity", "solidity", "extent", "aspect", "vertices"]))
forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(G_train, ys_train)
print(f"ต้นไม้ 1 ต้น: test {tree.score(G_test, ys_test):.3f} · rough {tree.score(G_rough, ys_rough):.3f}    random forest 200 ต้น: test {forest.score(G_test, ys_test):.3f} · rough {forest.score(G_rough, ys_rough):.3f}")
print("feature importance ของ random forest:", dict(zip(["circularity", "solidity", "extent", "aspect", "vertices"], forest.feature_importances_.round(3))))
""")

md("""
## 18 · SVM และ kernel

SVM หาเส้นแบ่งที่เว้นระยะจากข้อมูลทั้งสองฝั่งให้มากที่สุด · kernel RBF ทำให้เส้นแบ่งโค้งได้ · `gamma` ใหญ่ = แต่ละจุดมีอิทธิพลแคบ เส้นแบ่งคดตามข้อมูลฝึก
""")
code("""
from sklearn.svm import SVC

for gamma in (0.01, 1, 300):                               # ลองเปลี่ยน: เพิ่มค่าอื่น เช่น 0.1, 10, 3000
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma=gamma)).fit(G_train[:, :2], ys_train)
    print(f"gamma {gamma:>6}: train {svm.score(G_train[:, :2], ys_train):.3f} · test {svm.score(G_test[:, :2], ys_test):.3f} · จำนวน support vector {svm[-1].n_support_.sum()}")
""")

md("""
## 19 · Descriptor ของรูปทรงและของภาพ: Hu moments, Fourier descriptor และ HOG

descriptor คือ feature ที่ออกแบบให้ไม่เปลี่ยนเมื่อวัตถุถูกหมุน ย้าย หรือย่อขยาย · Fourier descriptor มองเส้นรอบรูปเป็นสัญญาณ: ฮาร์มอนิกต่ำ = รูปร่างหยาบ ฮาร์มอนิกสูง = รายละเอียด
""")
code("""
star = shapes_npz["X_train"][np.flatnonzero(ys_train == 4)[2]]
c = contour_of(star).reshape(-1, 2).astype(float)
step = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T))]
t = np.linspace(0, step[-1], 128, endpoint=False)
z = np.interp(t, step, np.r_[c[:, 0], c[0, 0]]) + 1j * np.interp(t, step, np.r_[c[:, 1], c[0, 1]])     # เส้นรอบรูปเป็นจำนวนเชิงซ้อน x + iy
F = np.fft.fft(z)
harmonics = 4                                              # ลองเปลี่ยน: 1, 2, 4, 8, 16
keep = np.zeros_like(F); keep[:harmonics + 1] = F[:harmonics + 1]; keep[-harmonics:] = F[-harmonics:]
rec = np.fft.ifft(keep)
plt.figure(figsize=(4, 4)); plt.plot(z.real, z.imag, color="0.7", lw=3, label="contour"); plt.plot(rec.real, rec.imag, "r", label=f"ฮาร์มอนิก ±{harmonics}")
plt.gca().invert_yaxis(); plt.axis("equal"); plt.legend(); plt.show()

hu = lambda im: -np.sign(h := cv2.HuMoments(cv2.moments(contour_of(im))).ravel()) * np.log10(np.abs(h) + 1e-30)
rotated = cv2.warpAffine(star, cv2.getRotationMatrix2D((64, 64), 40, 1.0), (128, 128))
print("Hu moments 4 ตัวแรก (หลัง log)  เดิม:", hu(star)[:4].round(2), " หมุน 40 องศา:", hu((rotated > 127).astype(np.uint8) * 255)[:4].round(2))
""")

md("""
## 20 · จัดกลุ่ม: k-means, GMM และ BIC

k-means ให้แต่ละจุดอยู่กลุ่มเดียว · GMM ให้ความน่าจะเป็นของทุกกลุ่ม และมี BIC ช่วยเลือกจำนวนกลุ่ม (ยิ่งต่ำยิ่งดี) · Otsu คือการจัดค่าเทาเป็น 2 กลุ่ม
""")
code("""
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

sample = page.reshape(-1, 1).astype(float)[::7]
t_otsu, _ = cv2.threshold(page, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"page_shaded.png: Otsu = {t_otsu:.0f}   กึ่งกลางของจุดศูนย์กลาง k-means = {KMeans(2, n_init=10, random_state=0).fit(sample).cluster_centers_.mean():.1f}")

radius = np.sqrt(np.bincount(labels.ravel())[1:] / np.pi).reshape(-1, 1)        # รัศมีจากพื้นที่ของ watershed ในข้อ 11
covariance = "tied"                                        # ลองเปลี่ยน: "tied" (ทุกกลุ่มความแปรปรวนเท่ากัน) กับ "diag" (แยกกลุ่ม)
bic = [GaussianMixture(k, covariance_type=covariance, n_init=5, reg_covar=1e-3, random_state=0).fit(radius).bic(radius) for k in range(1, 7)]
print(f"BIC ของรัศมีเหรียญที่ k = 1..6 ({covariance}): {np.round(bic, 1)} → เลือก k = {1 + int(np.argmin(bic))}")
""")

md("""
## 21 · มอง feature หลายมิติใน 2 มิติ: PCA และ t-SNE

PCA หมุนแกนให้แกนแรก ๆ เก็บความแปรปรวนมากที่สุด (เชิงเส้น ทำซ้ำได้ผลเดิม) · t-SNE จัดจุดให้เพื่อนบ้านยังอยู่ใกล้กัน (ระยะระหว่างกลุ่มไม่มีความหมาย)
""")
code("""
from sklearn.decomposition import PCA

Z = StandardScaler().fit_transform(G_train)
pca = PCA(2).fit(Z)                                        # ลองเปลี่ยน: ข้าม StandardScaler (ใช้ G_train ตรง ๆ) แล้วดูว่าแผนที่เปลี่ยนอย่างไร
P2 = pca.transform(Z)
print("สัดส่วนความแปรปรวนที่ 2 แกนแรกเก็บได้:", pca.explained_variance_ratio_.round(3), "รวม", pca.explained_variance_ratio_.sum().round(3))
plt.figure(figsize=(5, 4))
for i, name in enumerate(CLASSES):
    plt.scatter(*P2[ys_train == i].T, s=6, label=name)
plt.legend(fontsize=8); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.show()
""")

md("""
## 22 · DBSCAN

จัดกลุ่มตามความหนาแน่น: จุดที่ห่างกันไม่เกิน `eps` อยู่กลุ่มเดียวกันต่อกันเป็นลูกโซ่ · ไม่ต้องบอกจำนวนกลุ่ม · จุดที่ไม่มีเพื่อนบ้านพอเป็น noise (label −1)
""")
code("""
from sklearn.cluster import DBSCAN

binary = cv2.adaptiveThreshold(page, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
n_cc, cc, stats, cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
cent = cent[1:][stats[1:, cv2.CC_STAT_AREA] >= 15]         # จุดกลางของชิ้นตัวหนังสือ (ลบชิ้นเล็กกว่า 15 พิกเซล)
eps = 20                                                   # ลองเปลี่ยน: 8, 20, 45
line = DBSCAN(eps=eps, min_samples=3).fit_predict(cent[:, 1:2])                 # จัดกลุ่มด้วยพิกัด y อย่างเดียว
print(f"eps = {eps}: {line.max() + 1} บรรทัด (จริง 8) · จุดที่ไม่เข้ากลุ่ม {(line < 0).sum()}")
plt.figure(figsize=(8, 5)); plt.imshow(page, cmap="gray", alpha=0.4); plt.scatter(cent[:, 0], cent[:, 1], c=line, cmap="tab20", s=10); plt.axis("off"); plt.show()
""")

md("""
## 23 · Anomaly detection

เมื่อมีแต่ตัวอย่างของ "ปกติ" ให้เรียนว่าปกติหน้าตาอย่างไร แล้วให้คะแนนสิ่งใหม่ตามความต่างจากปกติ · ที่นี่ใช้ระยะถึงเพื่อนบ้านปกติที่ใกล้ที่สุด
""")
code("""
from sklearn.neighbors import NearestNeighbors


def crack_features(name, p=16):
    \"\"\"feature 2 ตัวของแพตช์: ค่าเฉลี่ยของ black-hat (จุดหรือเส้นที่เข้มกว่ารอบข้าง) · coherence (ทิศของ gradient ไปทางเดียวกันแค่ไหน: เส้น = สูง จุด = ต่ำ)\"\"\"
    g = cv2.GaussianBlur(cv2.imread(f"../02_lab/data/crack/{name}.png", cv2.IMREAD_GRAYSCALE).astype(np.float32), (0, 0), 1)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, ellipse(7))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    blocks = lambda a: a.reshape(512 // p, p, 512 // p, p).swapaxes(1, 2).reshape(-1, p * p).mean(axis=1)
    a, b, d = blocks(gx * gx), blocks(gy * gy), blocks(gx * gy)
    return np.c_[blocks(bh), np.sqrt((a - b) ** 2 + 4 * d * d) / (a + b + 1e-6)]


normal = np.vstack([crack_features(f"normal_{k}") for k in range(1, 5)])       # ฝึกจากผิวปกติอย่างเดียว
tests = np.vstack([crack_features(f"test_{k}") for k in range(1, 5)])
scaler = StandardScaler().fit(normal)
neighbors = 5                                              # ลองเปลี่ยน: 1, 5, 50
knn = NearestNeighbors(n_neighbors=neighbors).fit(scaler.transform(normal))
anomaly = knn.kneighbors(scaler.transform(tests))[0].mean(axis=1)
print(f"kNN distance ด้วย 2 feature: AP = {average_precision_score(label, anomaly):.3f}   (feature เดี่ยว std ในข้อ 15: AP = {average_precision_score(label, score):.3f})")
show([cv2.imread("../02_lab/data/crack/test_1.png", 0), anomaly[:1024].reshape(32, 32)], ["test_1.png", "คะแนนความผิดปกติของแต่ละแพตช์"], size=5)
""")

md("""
## 24 · RANSAC

least squares ใช้ทุกจุดเท่ากัน จุดผิดกลุ่ม (outlier) จึงดึงคำตอบให้เพี้ยน · RANSAC สุ่มจุดจำนวนน้อยที่สุดที่พอสร้างโมเดล (วงกลม = 3 จุด) แล้วนับว่ามีกี่จุดเห็นด้วย ทำซ้ำแล้วเก็บโมเดลที่มีผู้เห็นด้วยมากที่สุด
""")
code("""
import warnings
from skimage.measure import CircleModel, ransac
warnings.filterwarnings("ignore")

rng = np.random.default_rng(0)
outliers = 0.4                                             # ลองเปลี่ยน: 0.0, 0.2, 0.4, 0.6
n_bad = int(300 * outliers)
a = rng.uniform(0, 2 * np.pi, 300 - n_bad); b = rng.uniform(0.5 * np.pi, 1.5 * np.pi, n_bad)
pts = np.vstack([np.c_[300 + 90 * np.cos(a), 260 + 90 * np.sin(a)], np.c_[450 + 60 * np.cos(b), 260 + 60 * np.sin(b)]]) + rng.normal(0, 1, (300, 2))
ls = CircleModel(); ls.estimate(pts)
rs, inliers = ransac(pts, CircleModel, min_samples=3, residual_threshold=2, max_trials=500, rng=0)
print(f"วงกลมจริง รัศมี 90 · outlier {outliers:.0%}: least squares ได้รัศมี {ls.params[2]:.1f}   RANSAC ได้รัศมี {rs.params[2]:.1f} (inlier {inliers.sum()} จาก 300 จุด)")
th = np.linspace(0, 2 * np.pi, 200)
plt.figure(figsize=(5, 4)); plt.scatter(*pts[inliers].T, s=5, color="g"); plt.scatter(*pts[~inliers].T, s=5, color="0.6")
plt.plot(ls.params[0] + ls.params[2] * np.cos(th), ls.params[1] + ls.params[2] * np.sin(th), "r", label="least squares")
plt.plot(rs.params[0] + rs.params[2] * np.cos(th), rs.params[1] + rs.params[2] * np.sin(th), "g", label="RANSAC"); plt.axis("equal"); plt.legend(); plt.show()
""")

md("""
## 25 · ข้อมูลฝึกที่สร้างด้วยสคริปต์ และช่องว่างกับภาพจริง

ข้อมูลที่สร้างเองได้ label ถูกทุกตัวและไม่จำกัดจำนวน แต่โมเดลเรียนได้เฉพาะสิ่งที่สคริปต์สร้าง · ภาพจริงที่มีลักษณะนอกช่วงนั้นคือจุดที่โมเดลพลาด
""")
code("""
forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(G_train, ys_train)
shapes_img = cv2.imread(IMG + "bunchofshapes.jpg")
_, sb = cv2.threshold(cv2.cvtColor(shapes_img, cv2.COLOR_BGR2HSV)[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cs, _ = cv2.findContours(sb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
for c in sorted(cs, key=lambda c: cv2.boundingRect(c)[0]):
    one = np.zeros(sb.shape, np.uint8); cv2.drawContours(one, [c], -1, 255, -1)
    f = np.array(geom_features(one))
    inside = (f >= G_train.min(axis=0)) & (f <= G_train.max(axis=0))              # feature อยู่ในช่วงที่ชุดฝึกเคยมีหรือไม่
    print(f"ทายว่า {CLASSES[forest.predict([f])[0]]:10s} circularity {f[0]:.3f} aspect {f[3]:.2f} มุม {int(f[4])}   feature ที่อยู่นอกช่วงของชุดฝึก: {[n for n, ok in zip(['circularity', 'solidity', 'extent', 'aspect', 'vertices'], inside) if not ok]}")
column = 2                                                 # ลองเปลี่ยน: 0-4 (circularity · solidity · extent · aspect · vertices)
print(f"ช่วงของ feature ตัวที่ {column} ในชุดฝึก: {G_train[:, column].min():.3f} ถึง {G_train[:, column].max():.3f}")
""")

md("""
---
จบ notebook ทฤษฎี · ไปที่ `../02_lab/README.md` แล้วเริ่มขั้นที่ 1 ของ LAB
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": LAB}})
out = os.path.join(LAB, "theory.ipynb")
nbf.write(nb, out)
print("wrote", os.path.normpath(out), "cells:", len(cells))

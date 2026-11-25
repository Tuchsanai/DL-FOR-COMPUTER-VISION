#!/usr/bin/env python3
"""สร้าง 01_theory/theory.ipynb ของ LAB 2 (sample code สั้น ๆ ของทฤษฎีข้อ 1-22) แล้วรันทุก cell

  python week02/lab2_filter/01_theory/tools/make_theory_notebook.py     # รันใน container (ต้องมีภาพใน 02_lab/data ก่อน)
"""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
THEORY = os.path.normpath(os.path.join(HERE, ".."))
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# LAB 2 · Notebook ทฤษฎี: การกรองภาพ noise ขอบ และ machine learning กับการกรองภาพ

รันทีละ cell จากบนลงล่าง (Shift + Enter) · ทุกหัวข้อมีบรรทัด `# ลองเปลี่ยน` ให้แก้ค่าแล้วรันซ้ำเพื่อดูว่าผลเปลี่ยนอย่างไร
เลขข้อตรงกับ `README.md` ของโฟลเดอร์นี้ (22 ข้อ) · ทำ notebook นี้ให้จบก่อนวางพรอมต์ใน `../02_lab`
cell ของข้อ 15 สร้างข้อมูลฝึกที่ข้อ 16–18 ใช้ต่อ จึงต้องรันตามลำดับ · ทั้ง notebook ใช้เวลารันราว 1–2 นาที

# ภาค A · ตัวกรองแบบคลาสสิก
""")

code("""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

plt.rcParams["font.family"] = ["Loma", "DejaVu Sans"]   # ฟอนต์ที่มีอักษรไทย (มีอยู่ใน container)
IMG = "../../../images/"                                 # โฟลเดอร์ภาพของรีโป
DATA = "../02_lab/data/"                                 # ภาพที่ถูกทำให้เสีย
print("OpenCV", cv2.__version__)

clean = cv2.imread(IMG + "Taj_Mahal.jpg")                # ภาพต้นฉบับ = เฉลย
noisy_a = cv2.imread(DATA + "taj_noisy_a.png")
noisy_b = cv2.imread(DATA + "taj_noisy_b.png")
blurred = cv2.imread(DATA + "taj_blur.png")
ZOOM = (slice(300, 400), slice(350, 450))                # บริเวณ 100x100 ที่ใช้ซูมดู


def score(img, ref=clean):
    \"\"\"คืน (PSNR, SSIM) ของ img เทียบกับ ref\"\"\"
    return cv2.PSNR(ref, img), structural_similarity(ref, img, channel_axis=2)


def show(images, titles, size=3.6, zoom=True, ref=clean):
    \"\"\"แสดงภาพ BGR หลายภาพในแถวเดียว (ซูมบริเวณ ZOOM) พร้อม PSNR และ SSIM ใต้ชื่อ\"\"\"
    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size + 0.5))
    for a, im, t in zip(np.atleast_1d(ax), images, titles):
        if im.ndim == 3 and im.shape == ref.shape:
            p, s = score(im, ref)
            t = f"{t}\\nPSNR {p:.2f}  SSIM {s:.3f}"
        view = im[ZOOM] if zoom else im
        if view.ndim == 2:
            a.imshow(view, cmap="gray")
        else:
            a.imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), interpolation="nearest")
        a.set_title(t, fontsize=10); a.axis("off")
    plt.show()
""")

md("""
## 1 · kernel และ convolution

ค่าใหม่ของพิกเซล = ผลรวมของ (ค่าพิกเซลในหน้าต่างรอบ ๆ × น้ำหนักใน kernel)
ผลรวมของ kernel = 1 → ความสว่างเฉลี่ยของภาพเท่าเดิม · ผลรวม = 0 → บริเวณเรียบได้ 0 เหลือแต่จุดที่ค่าเปลี่ยน (ขอบ)
""")
code("""
gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
patch = gray[300:305, 400:405].astype(np.float64)
print("แพตช์ 5x5:\\n", patch.astype(int))

kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]], np.float64)                # ลองเปลี่ยน: np.ones((3, 3)) / 9  หรือเปลี่ยนเลข 5 เป็น 4
window = patch[1:4, 1:4]                                   # หน้าต่าง 3x3 รอบพิกเซลกลาง
print("คำนวณมือ   :", (window * kernel).sum())
out = cv2.filter2D(gray, cv2.CV_64F, kernel)               # CV_64F = เก็บผลเป็นทศนิยม ไม่ตัดค่าติดลบ
print("cv2.filter2D:", out[302, 402])
print(f"ผลรวมของ kernel = {kernel.sum():.2f}   ค่าเฉลี่ยของภาพ ก่อน {gray.mean():.2f}  หลัง {out.mean():.2f}   ต่ำสุด {out.min():.0f}  สูงสุด {out.max():.0f}")
""")

md("""
## 2 · noise 2 แบบ

**Gaussian noise**: ทุกพิกเซลถูกบวกด้วยเลขสุ่มเล็ก ๆ ที่กระจายเป็นรูประฆัง (ค่า σ บอกความแรง)
**Salt-and-pepper noise**: พิกเซลส่วนน้อยถูกแทนด้วย 0 หรือ 255 ส่วนที่เหลือไม่เปลี่ยนเลย
""")
code("""
rng = np.random.default_rng(0)
sigma = 20                                                 # ลองเปลี่ยน: 5, 20, 50
gauss = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, 255).astype(np.uint8)

fraction = 0.05                                            # ลองเปลี่ยน: 0.01, 0.05, 0.20
sp = clean.copy()
r = rng.random(clean.shape[:2])
sp[r < fraction / 2] = 0
sp[r > 1 - fraction / 2] = 255

for name, img in [("Gaussian", gauss), ("salt-and-pepper", sp)]:
    diff = img.astype(int) - clean.astype(int)
    same = (np.abs(diff).sum(axis=2) == 0).mean()
    print(f"{name:16s} std ของผลต่าง = {diff.std():5.1f}   พิกเซลที่ไม่เปลี่ยน = {same:.1%}")
show([clean, gauss, sp], ["ต้นฉบับ", f"Gaussian sigma {sigma}", f"salt-and-pepper {fraction:.0%}"])
""")

md("""
## 3 · วัดคุณภาพ: MSE, PSNR และ SSIM

`MSE` = ค่าเฉลี่ยของผลต่างยกกำลังสอง · `PSNR = 10·log10(255² / MSE)` หน่วย dB ยิ่งสูงยิ่งใกล้ต้นฉบับ
`SSIM` เทียบโครงสร้างในหน้าต่างเล็ก ๆ (ความสว่าง คอนทราสต์ รูปแบบ) มีค่า 0–1 ยิ่งใกล้ 1 ยิ่งเหมือน
""")
code("""
def psnr_by_hand(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse), mse

for name, img in [("noisy a", noisy_a), ("noisy b", noisy_b), ("blur", blurred)]:
    p, mse = psnr_by_hand(clean, img)
    print(f"{name:8s} MSE = {mse:7.1f}   PSNR คำนวณเอง = {p:.2f} dB   cv2.PSNR = {cv2.PSNR(clean, img):.2f} dB   SSIM = {score(img)[1]:.3f}")
shift = 20                                                 # ลองเปลี่ยน: 5, 20, 50 (ทำให้ทั้งภาพสว่างขึ้นเท่ากันทุกพิกเซล)
brighter = np.clip(clean.astype(int) + shift, 0, 255).astype(np.uint8)
print(f"สว่างขึ้น {shift}: PSNR = {cv2.PSNR(clean, brighter):.2f} dB   SSIM = {score(brighter)[1]:.3f}   (PSNR ต่ำแต่โครงสร้างของภาพยังครบ)")
show([clean, noisy_a, noisy_b, blurred, brighter], ["ต้นฉบับ", "noisy a", "noisy b", "blur", f"สว่างขึ้น {shift}"], size=3.1)
""")

md("""
## 4 · ตัวกรองเชิงเส้น: box และ Gaussian

ทั้งคู่แทนพิกเซลด้วยค่าเฉลี่ยถ่วงน้ำหนักของเพื่อนบ้าน · box ให้น้ำหนักเท่ากันทุกช่อง · Gaussian ให้น้ำหนักกับพิกเซลใกล้มากกว่า
kernel ใหญ่ขึ้น noise ลดลง แต่รายละเอียดก็หายไปด้วย
""")
code("""
k = 5                                                      # ลองเปลี่ยน: 3, 5, 9, 15 (ต้องเป็นเลขคี่)
box = cv2.blur(noisy_a, (k, k))
gau = cv2.GaussianBlur(noisy_a, (k, k), 0)                 # sigma = 0 หมายถึงให้ OpenCV คำนวณจากขนาด kernel
print("น้ำหนักของ Gaussian 1 มิติ:", np.round(cv2.getGaussianKernel(k, 0).ravel(), 3))
show([noisy_a, box, gau], ["noisy a", f"box {k}x{k}", f"Gaussian {k}x{k}"])
""")

md("""
## 5 · Median filter

แทนพิกเซลด้วย **ค่ากลาง** (เรียงลำดับแล้วเอาตัวกลาง) ของหน้าต่าง ไม่ใช่ค่าเฉลี่ย
ค่าที่ผิดปกติมาก ๆ (0 หรือ 255) ไม่มีทางเป็นค่ากลาง จึงถูกทิ้งไปทั้งหมด และขอบยังคมเพราะไม่มีการเฉลี่ยข้ามขอบ
""")
code("""
row = np.array([100, 102, 101, 255, 100, 99, 0, 101, 100], np.float64)   # ลองเปลี่ยน: ใส่ 255 ติดกัน 2 ตัว แล้วดูว่า median ของ 3 ยังลบได้ไหม
pad = np.pad(row, 1, mode="edge")
print("ข้อมูล      :", row.astype(int))
print("mean ของ 3  :", np.round([pad[i:i + 3].mean() for i in range(len(row))]).astype(int))
print("median ของ 3:", np.array([np.median(pad[i:i + 3]) for i in range(len(row))]).astype(int))

k = 3                                                      # ลองเปลี่ยน: 3, 5, 9
show([noisy_b, cv2.GaussianBlur(noisy_b, (k, k), 0), cv2.medianBlur(noisy_b, k)], ["noisy b", f"Gaussian {k}x{k}", f"median {k}x{k}"])
""")

md("""
## 6 · Bilateral filter

ค่าเฉลี่ยถ่วงน้ำหนัก 2 ชั้น: ใกล้กัน **และ** สีใกล้กัน จึงได้น้ำหนักมาก · พิกเซลที่อยู่อีกฝั่งของขอบสีต่างกันมาก ได้น้ำหนักเกือบ 0 ขอบจึงไม่เบลอ
`sigmaColor` = ยอมให้สีต่างกันได้แค่ไหนจึงยังนับเป็นพวกเดียวกัน · `sigmaSpace` = ไกลแค่ไหน
""")
code("""
d, sigma_color, sigma_space = 9, 50, 50                    # ลองเปลี่ยน: sigma_color เป็น 10 หรือ 150
bil_a = cv2.bilateralFilter(noisy_a, d, sigma_color, sigma_space)
bil_b = cv2.bilateralFilter(noisy_b, d, sigma_color, sigma_space)
show([noisy_a, cv2.GaussianBlur(noisy_a, (9, 9), 0), bil_a, noisy_b, bil_b],
     ["noisy a", "a: Gaussian 9x9", "a: bilateral", "noisy b", "b: bilateral"], size=3.1)
""")

md("""
## 7 · อนุพันธ์ของภาพ: Sobel และ Laplacian

ขอบ = จุดที่ค่าพิกเซลเปลี่ยนเร็ว = อนุพันธ์มีขนาดมาก · อนุพันธ์ **ติดลบได้** (สว่างไปมืด) จึงต้องเก็บผลเป็น `CV_64F` ไม่ใช่ `CV_8U`
อนุพันธ์ขยาย noise เพราะ noise คือค่าที่เปลี่ยนเร็วระหว่างพิกเซลติดกัน จึงควร blur ก่อนหาขอบ
""")
code("""
gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
sx8 = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
sx64 = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
print(f"Sobel x มากกว่า 50:  CV_8U {int((sx8 > 50).sum()):,}   CV_64F (ค่าสัมบูรณ์) {int((np.abs(sx64) > 50).sum()):,}   ที่ติดลบ {int((sx64 < -50).sum()):,}")

thr = 100                                                  # ลองเปลี่ยน: 50, 100, 200
for name, img in [("ต้นฉบับ", clean), ("noisy a", noisy_a), ("noisy a + Gaussian 5x5", cv2.GaussianBlur(noisy_a, (5, 5), 0))]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))
    lap = cv2.Laplacian(g, cv2.CV_64F)
    print(f"{name:24s} พิกเซลขอบ (ขนาด gradient > {thr}) = {int((mag > thr).sum()):7,}   std ของ Laplacian = {lap.std():5.1f}")
""")

md("""
## 8 · Unsharp mask

`ภาพคม = ภาพ + amount × (ภาพ − ภาพเบลอ)` · ส่วนในวงเล็บคือรายละเอียด (ความถี่สูง) ที่ถูกบวกกลับเข้าไปให้แรงขึ้น
ขอบชันขึ้นจึงดูคม แต่ noise ก็เป็นความถี่สูงเหมือนกัน จึงถูกขยายไปด้วย · รายละเอียดที่หายไปแล้วจากการเบลอไม่กลับมา
""")
code("""
def unsharp(img, amount, sigma=2):
    low = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, low, -amount, 0)      # addWeighted ตันที่ 0 และ 255 ไม่วนกลับ

amount = 1.5                                               # ลองเปลี่ยน: 0.5, 1.5, 3.0
show([blurred, unsharp(blurred, amount), noisy_a, unsharp(noisy_a, amount)],
     ["blur", f"blur + unsharp {amount}", "noisy a", f"noisy a + unsharp {amount}"])
""")

md("""
## 9 · ลำดับของตัวกรอง

ภาพจริงมักเสียหลายแบบพร้อมกัน · ลำดับของตัวกรองมีผล เพราะตัวกรองแบบเฉลี่ยจะเกลี่ยจุดขาวดำให้เป็นรอยด่างที่ median ลบไม่ได้แล้ว
หลัก: ลบสิ่งที่ผิดปกติมากที่สุดก่อน (median) แล้วจึงลด noise ที่เหลือ
""")
code("""
lisa = cv2.imread(IMG + "lisa.jpg")
mixed = cv2.imread(DATA + "lisa_mixed.png")
ZOOM_FACE = (slice(380, 540), slice(300, 460))             # ซูมที่แก้มและใบหู

a = cv2.medianBlur(cv2.GaussianBlur(mixed, (5, 5), 0), 3)  # Gaussian ก่อน แล้ว median
b = cv2.GaussianBlur(cv2.medianBlur(mixed, 3), (5, 5), 0)  # ลองเปลี่ยน: ขนาด kernel หรือเปลี่ยนตัวที่สองเป็น cv2.bilateralFilter(..., 9, 40, 5)
ZOOM_TAJ, ZOOM = ZOOM, ZOOM_FACE
show([lisa, mixed, a, b], ["ต้นฉบับ", "lisa_mixed", "Gaussian แล้ว median", "median แล้ว Gaussian"], ref=lisa)
ZOOM = ZOOM_TAJ                                            # กลับไปใช้บริเวณซูมของ Taj_Mahal สำหรับข้อถัดไป
""")

md("""
## 10 · Non-local means และ BM3D

เฉลี่ยพิกเซลกับพิกเซลอื่นที่ **แพตช์รอบตัวคล้ายกัน** ไม่ว่าอยู่ใกล้หรือไกล · `h` กำหนดว่าต้องคล้ายแค่ไหนจึงนำมาเฉลี่ย
BM3D นำแพตช์ที่คล้ายกันมาซ้อนเป็นก้อนแล้วลด noise ทั้งก้อน · ค่า `h` ของ BM3D ที่เหมาะคือค่าใกล้ σ ของ noise
""")
code("""
def bm3d(img, h):
    return cv2.merge([cv2.xphoto.bm3dDenoising(img[:, :, c], h=float(h)) for c in range(3)])   # ทำทีละช่องสี

h_nlm = 8                                                  # ลองเปลี่ยน: 4, 8, 20
h_bm3d = 20                                                # ลองเปลี่ยน: 10, 20, 30
nlm = cv2.fastNlMeansDenoisingColored(noisy_a, None, h_nlm, h_nlm, 7, 21)     # แพตช์ 7 หน้าต่างค้นหา 21
show([noisy_a, cv2.bilateralFilter(noisy_a, 9, 50, 50), nlm, bm3d(noisy_a, h_bm3d)],
     ["noisy a", "bilateral 9, 50, 50", f"non-local means h={h_nlm}", f"BM3D h={h_bm3d}"])
""")

md("""
## 11 · การค้นหาค่าของตัวกรอง และการประมาณ noise โดยไม่มีเฉลย

grid search = ลองทุกชุดของค่า แล้วเลือกชุดที่ PSNR สูงสุด · **ต้องมีภาพต้นฉบับ** จึงทำกับภาพถ่ายจริงไม่ได้
ทางที่ใช้กับภาพจริงได้: วัด σ ของ noise จากบริเวณที่ควรเรียบของภาพที่มี noise เอง
""")
code("""
import itertools
grid = itertools.product((5, 9), (30, 50, 75, 100), (2, 5, 50))        # ลองเปลี่ยน: เพิ่มค่า เช่น (5, 9, 13)
results = sorted(((cv2.PSNR(clean, cv2.bilateralFilter(noisy_a, d, sc, ss)), d, sc, ss) for d, sc, ss in grid), reverse=True)
print(f"ลอง {len(results)} ชุด")
print("ดีที่สุด  : PSNR %.2f dB ที่ d=%d sigmaColor=%d sigmaSpace=%d" % results[0])
print("แย่ที่สุด : PSNR %.2f dB ที่ d=%d sigmaColor=%d sigmaSpace=%d" % results[-1])

sky = (slice(20, 80), slice(20, 120))                      # ลองเปลี่ยน: (slice(300, 360), slice(350, 450)) ซึ่งเป็นบริเวณลวดลาย
print(f"std ในบริเวณนี้: ภาพที่มี noise {noisy_a[sky].std():.2f}   ภาพต้นฉบับ {clean[sky].std():.2f}   (sigma จริงของ noise = 20)")
""")

md("""
## 12 · โดเมนความถี่: DFT และ low-pass

ภาพ = ผลรวมของคลื่นหลายความถี่ · ความถี่ต่ำ = ส่วนที่เปลี่ยนช้า · ความถี่สูง = ขอบ ลวดลาย และ noise
noise เพิ่มพลังงานทุกความถี่ · blur ลดความถี่สูง (เป็น low-pass)
""")
code("""
def power_spectrum(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    win = np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None, :]      # ลดผลของขอบภาพ
    return np.abs(np.fft.fft2((g - g.mean()) * win)) ** 2

H_, W_ = clean.shape[:2]
radius = np.sqrt(np.fft.fftfreq(H_)[:, None] ** 2 + np.fft.fftfreq(W_)[None, :] ** 2)   # ความถี่ของแต่ละช่อง (รอบต่อพิกเซล)
cut = 0.25                                                 # ลองเปลี่ยน: 0.05, 0.10, 0.25
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (name, img) in zip(ax, [("ต้นฉบับ", clean), ("noisy a", noisy_a), ("blur", blurred)]):
    p = power_spectrum(img)
    print(f"{name:8s} สัดส่วนพลังงานที่ความถี่สูงกว่า {cut} = {p[radius > cut].sum() / p.sum():.3%}")
    a.imshow(np.fft.fftshift(np.log10(p + 1)), cmap="magma", vmin=3, vmax=11); a.set_title(name); a.axis("off")
plt.show()
""")

md("""
## 13 · blur คือ convolution กับ PSF

PSF = ภาพของจุดแสง 1 จุด · ภาพเบลอ = ภาพคม ∗ PSF · ในโดเมนความถี่คือการคูณด้วย H(f)
Gaussian: H(f) = exp(−2π²σ²f²) ลดลงเรียบ · motion blur ยาว L พิกเซล: H เป็น 0 ที่ f = 1/L, 2/L, ...
""")
code("""
sigma = 2.0                                                # ลองเปลี่ยน: 1, 2, 3
L = 9                                                      # ลองเปลี่ยน: 5, 9, 15
f = np.array([0.05, 0.10, 0.15, 0.20, 0.25])
print("ความถี่             :", f)
print("H ของ Gaussian      :", np.round(np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2), 3))
print("|H| ของ motion blur :", np.round(np.abs(np.sin(np.pi * L * f) / (L * np.sin(np.pi * f))), 3), f"  เป็น 0 ที่ f = 1/{L} = {1 / L:.3f}")

motion = cv2.filter2D(clean, -1, np.full((1, L), 1 / L))   # PSF เส้นแนวนอนยาว L พิกเซล
show([clean, cv2.GaussianBlur(clean, (0, 0), sigma), motion], ["ต้นฉบับ", f"Gaussian PSF sigma {sigma}", f"motion PSF {L} px"])
""")

md("""
## 14 · Deconvolution: Wiener และ Richardson–Lucy

inverse filter หารด้วย H ตรง ๆ จึงขยาย noise ไม่จำกัดที่ความถี่ที่ H เกือบ 0 · Wiener ใส่เบรก K: คูณด้วย H / (H² + K)
อัตราขยายสูงสุดของ Wiener = 1 / (2√K) · K เล็ก = กู้แรงแต่ขยาย noise · สมมติ σ ใหญ่เกินจริงเสียหายกว่าเล็กเกิน
""")
code("""
def wiener(img, sigma, K, pad=32):
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101).astype(np.float64)   # เติมขอบแบบสะท้อน
    fy = np.fft.fftfreq(p.shape[0])[:, None]; fx = np.fft.fftfreq(p.shape[1])[None, :]
    H = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    out = [np.real(np.fft.ifft2(np.fft.fft2(p[:, :, c]) * H / (H ** 2 + K))) for c in range(3)]
    return np.clip(np.rint(np.stack(out, 2)[pad:-pad, pad:-pad]), 0, 255).astype(np.uint8)

sigma_assumed = 2.0                                        # ลองเปลี่ยน: 1.5, 2.0, 2.5 (ค่าจริงคือ 2)
K = 0.001                                                  # ลองเปลี่ยน: 0.0001, 0.001, 0.01
print(f"อัตราขยายสูงสุด = {1 / (2 * np.sqrt(K)):.1f} เท่า")
show([blurred, unsharp(blurred, 3.0), wiener(blurred, sigma_assumed, K)],
     ["blur", "unsharp amount 3", f"Wiener sigma {sigma_assumed} K {K}"])
""")

md("""
---
# ภาค B · machine learning กับการกรองภาพ

## 15 · machine learning กับภาพ: feature, target, ภาพฝึกและภาพทดสอบ

ตัวอย่าง 1 ตัว = (feature x, target y) · งานลด noise: x = แพตช์ k×k ของภาพที่มี noise · y = พิกเซลกลางของภาพสะอาด
ภาพฝึกกับภาพทดสอบต้องเป็น **คนละภาพ** · cell นี้สร้างข้อมูลฝึกที่ข้อ 16–18 ใช้ต่อ
""")
code("""
from numpy.lib.stride_tricks import sliding_window_view

TRAIN = ["Karate01.jpg", "coffee_view.jpeg", "scan.jpeg", "house.jpg"]          # ไม่มี Taj_Mahal.jpg

def all_patches(gray, k):
    r = k // 2
    pad = cv2.copyMakeBorder(gray, r, r, r, r, cv2.BORDER_REFLECT_101)
    return sliding_window_view(pad, (k, k)).reshape(-1, k * k)                  # 1 แถว = แพตช์รอบพิกเซล 1 ตัว

def make_pairs(sigma, k=7, n_per_image=20000):             # ลองเปลี่ยน: n_per_image 2000 หรือ 50000
    Xs, ys = [], []
    for i, name in enumerate(TRAIN):
        g = cv2.cvtColor(cv2.imread(IMG + name), cv2.COLOR_BGR2GRAY)
        rng = np.random.default_rng(i)
        noisy = np.clip(g + rng.normal(0, sigma, g.shape), 0, 255).astype(np.uint8)
        idx = rng.integers(0, g.size, n_per_image)
        Xs.append(all_patches(noisy, k)[idx].astype(np.float32)); ys.append(g.ravel()[idx].astype(np.float32))
    return np.vstack(Xs), np.concatenate(ys)

X, y = make_pairs(sigma=20)
print("X:", X.shape, " y:", y.shape)
print("ตัวอย่างที่ 0: แพตช์ 7x7 ที่มี noise (แถวกลาง) =", X[0].reshape(7, 7)[3].astype(int), " -> พิกเซลกลางของภาพสะอาด =", int(y[0]))
""")

md("""
## 16 · Least squares, ridge และ lasso: kernel ที่เรียนจากข้อมูล

linear regression บนแพตช์ = convolution · น้ำหนัก 49 ตัวที่เรียนได้คือ kernel 7×7
ridge ดึงน้ำหนักเข้าหา 0 เล็กน้อย · lasso บีบน้ำหนักที่ช่วยน้อยให้เป็น 0 พอดี
""")
code("""
from sklearn.linear_model import Lasso, Ridge

model = Ridge(alpha=1.0).fit(X, y)                         # ลองเปลี่ยน: Lasso(alpha=5.0, max_iter=5000)
kernel = model.coef_.reshape(7, 7).astype(np.float64)
print(f"น้ำหนักกลาง {kernel[3, 3]:.3f}   ผลรวม {kernel.sum():.3f}   จำนวนที่ไม่เป็น 0: {(np.abs(kernel) > 1e-4).sum()}")
learned = np.clip(np.rint(cv2.filter2D(noisy_a, cv2.CV_64F, kernel) + model.intercept_), 0, 255).astype(np.uint8)

plt.figure(figsize=(3.2, 3.2)); plt.imshow(kernel, cmap="RdBu_r", vmin=-kernel.max(), vmax=kernel.max()); plt.title("kernel ที่เรียนได้"); plt.colorbar(); plt.show()
show([noisy_a, cv2.GaussianBlur(noisy_a, (3, 3), 0), learned], ["noisy a", "Gaussian 3x3", "kernel 7x7 ที่เรียนจากภาพอื่น"])
""")

md("""
## 17 · Blind-spot: เรียนจากภาพที่มี noise อย่างเดียว

ทายพิกเซลกลางจากเพื่อนบ้าน 48 ตัว โดย **ปิดพิกเซลกลาง** · ทั้ง feature และ target มาจากภาพที่มี noise ภาพเดียว ไม่ใช้ภาพสะอาด
ใช้ได้เมื่อ noise ของพิกเซลต่าง ๆ เป็นอิสระต่อกัน
""")
code("""
target_img = noisy_a                                       # ลองเปลี่ยน: cv2.imread("../02_lab/data/taj_noisy_corr.png")  (noise ที่สัมพันธ์กัน)
g = cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY)
P = all_patches(g, 7)
idx = np.random.default_rng(0).integers(0, g.size, 100000)
keep = np.ones(49, bool)
keep[24] = False                                           # ลองเปลี่ยน: ใส่ # หน้าบรรทัดนี้ (ไม่ปิดช่องกลาง) แล้วดูน้ำหนักกลางและภาพผล
bs = Ridge(alpha=1.0).fit(P[idx][:, keep].astype(np.float32), P[idx][:, 24].astype(np.float32))
k_bs = np.zeros(49); k_bs[keep] = bs.coef_
out = np.clip(np.rint(cv2.filter2D(target_img, cv2.CV_64F, k_bs.reshape(7, 7)) + bs.intercept_), 0, 255).astype(np.uint8)
print(f"น้ำหนักกลาง {k_bs[24]:.2f}   ผลรวมของเพื่อนบ้าน 8 ตัวรอบกลาง {k_bs.reshape(7, 7)[2:5, 2:5].sum():.3f}")
show([target_img, out], ["ภาพที่มี noise (ข้อมูลฝึกทั้งหมด)", "blind-spot ridge 7x7"])
""")

md("""
## 18 · Ensemble ของต้นไม้: random forest และ gradient boosting

ต้นไม้ = ชุดคำถาม "feature นี้มากกว่าค่านี้ไหม" · gradient boosting = ต้นเล็กจำนวนมาก แต่ละต้นแก้ส่วนที่ต้นก่อนหน้ายังผิด
เป็นโมเดลไม่เชิงเส้น จึงให้คำตอบต่างกันตามหน้าตาของแพตช์ได้ ซึ่ง kernel ในข้อ 16 ทำไม่ได้
""")
code("""
from sklearn.ensemble import HistGradientBoostingRegressor

mu = X.mean(1, keepdims=True)                              # จัด feature: ลบค่าเฉลี่ยของแพตช์ออก
gb = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, random_state=0)   # ลองเปลี่ยน: max_iter 20 หรือ 300
gb.fit(X - mu, y - mu[:, 0])

def gb_denoise(img):
    out = np.empty(img.shape, np.float32)
    for c in range(3):
        P = all_patches(img[:, :, c], 7).astype(np.float32); m = P.mean(1, keepdims=True)
        out[:, :, c] = (gb.predict(P - m) + m[:, 0]).reshape(img.shape[:2])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)

test_img = noisy_a                                         # ลองเปลี่ยน: cv2.imread("../02_lab/data/taj_noisy_s40.png")  (noise แรงกว่าที่ฝึก)
show([test_img, learned if test_img is noisy_a else cv2.GaussianBlur(test_img, (5, 5), 0), gb_denoise(test_img)],
     ["ภาพทดสอบ", "ตัวกรองเชิงเส้น", "gradient boosting (ฝึกที่ sigma 20)"])
""")

md("""
## 19 · PCA ของแพตช์

แพตช์ 8×8 เขียนเป็นผลรวมของ "แพตช์พื้นฐาน" 64 ตัวได้ · ภาพจริงใช้ตัวแรก ๆ เป็นหลัก ส่วน noise กระจายเท่ากันทุกตัว
ลด noise โดยคูณสัมประสิทธิ์แต่ละตัวด้วย var / (var + σ²)
""")
code("""
from sklearn.decomposition import PCA

parts = []
for name in TRAIN:
    g = cv2.cvtColor(cv2.imread(IMG + name), cv2.COLOR_BGR2GRAY)
    p = sliding_window_view(g, (8, 8))[::7, ::7].reshape(-1, 64).astype(np.float32)
    parts.append(p - p.mean(1, keepdims=True))
pca = PCA(n_components=64).fit(np.vstack(parts))
n = 8                                                      # ลองเปลี่ยน: 4, 16, 32
print(f"{n} components แรกอธิบายความแปรปรวน {pca.explained_variance_ratio_[:n].sum():.1%}")
for s in (10, 20, 40):
    shrink = pca.explained_variance_ / (pca.explained_variance_ + s ** 2)
    print(f"noise sigma {s:2d}: ตัวคูณของ component ที่ 1, 8, 32 = {shrink[0]:.2f}, {shrink[7]:.2f}, {shrink[31]:.2f}")
fig, ax = plt.subplots(1, 8, figsize=(12, 1.8))
for i, a in enumerate(ax):
    a.imshow(pca.components_[i].reshape(8, 8), cmap="gray"); a.axis("off"); a.set_title(f"#{i + 1}", fontsize=9)
plt.show()
""")

md("""
## 20 · วัดผลของ classifier: confusion matrix, precision, recall, F1

precision = ที่บอกว่าใช่ ใช่จริงกี่ส่วน · recall = ของที่ใช่จริง เจอกี่ส่วน · F1 รวมสองค่า
เมื่อชนิดที่สนใจมีน้อย (เช่น พิกเซลขอบ) accuracy สูงได้ทั้งที่โมเดลไม่ได้ทำอะไรเลย
""")
code("""
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

# ฉากสังเคราะห์: สี่เหลี่ยมสว่างบนพื้นมืด รู้ขอบจริงทุกพิกเซล แล้วเติม noise
scene = np.full((120, 120), 80.0); scene[30:90, 40:100] = 170
truth = np.zeros((120, 120), bool); truth[29:91, 39:101] = True; truth[31:89, 41:99] = False      # เส้นขอบหนา 2 พิกเซล
noisy_scene = np.clip(scene + np.random.default_rng(0).normal(0, 25, scene.shape), 0, 255).astype(np.uint8)
g = cv2.GaussianBlur(noisy_scene, (0, 0), 1).astype(np.float32)
mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

thr = 100                                                  # ลองเปลี่ยน: 40, 100, 200 แล้วดูว่า precision กับ recall สวนทางกันอย่างไร
pred = mag > thr
p, r, f1, _ = precision_recall_fscore_support(truth.ravel(), pred.ravel(), average="binary")
print("confusion matrix (แถว = จริง, คอลัมน์ = ทาย):\\n", confusion_matrix(truth.ravel(), pred.ravel()))
print(f"precision {p:.3f}   recall {r:.3f}   F1 {f1:.3f}   accuracy {accuracy_score(truth.ravel(), pred.ravel()):.3f}")
print(f"ถ้าทายว่าไม่ใช่ขอบทุกพิกเซล: accuracy {1 - truth.mean():.3f} แต่ recall 0")
show([noisy_scene, truth.astype(np.uint8) * 255, pred.astype(np.uint8) * 255], ["ฉากที่มี noise", "ขอบจริง", f"Sobel > {thr}"], zoom=False)
""")

md("""
## 21 · Gaussian process และ Bayesian optimisation

Gaussian process ทายทั้งค่าเฉลี่ยและความไม่แน่ใจจากจุดที่ลองแล้วไม่กี่จุด · expected improvement เลือกจุดถัดไปที่ค่าเฉลี่ยสูงหรือความไม่แน่ใจมาก
cell นี้ค้นหาค่า h ของ non-local means (ตรึง hColor ที่ 15) ที่ให้ PSNR สูงสุด
""")
code("""
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

def objective(h):
    return cv2.PSNR(clean, cv2.fastNlMeansDenoisingColored(noisy_a, None, float(h), 15.0, 7, 21))

tried = [2.0, 12.0, 21.0, 30.0, 40.0]                      # จุดเริ่มต้น 5 จุด
n_more = 3                                                 # ลองเปลี่ยน: 0, 3, 8 (จำนวนจุดที่ให้เลือกเอง)
xs = np.linspace(2, 40, 200)
for step in range(n_more + 1):
    values = [objective(h) for h in tried]
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(0.3, nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-2)),
                                  normalize_y=True, n_restarts_optimizer=3, random_state=0)
    gp.fit((np.array(tried)[:, None] - 2) / 38, values)
    mean, std = gp.predict((xs[:, None] - 2) / 38, return_std=True)
    z = (mean - max(values)) / np.maximum(std, 1e-9)
    ei = (mean - max(values)) * norm.cdf(z) + std * norm.pdf(z)
    nxt = float(xs[ei.argmax()])
    if step < n_more:
        tried.append(nxt)
print(f"ลองทั้งหมด {len(tried)} จุด: ดีที่สุด {max(values):.2f} dB ที่ h = {tried[int(np.argmax(values))]:.1f}   จุดถัดไปที่จะเลือก h = {nxt:.1f}")
plt.figure(figsize=(8, 3.6))
plt.plot(xs, mean, label="GP mean"); plt.fill_between(xs, mean - 2 * std, mean + 2 * std, alpha=0.2, label="± 2 std")
plt.plot(tried, values, "o", color="#d62728", label="จุดที่ลองแล้ว"); plt.axvline(nxt, color="green", ls="--", label="จุดถัดไป")
plt.xlabel("h"); plt.ylabel("PSNR (dB)"); plt.legend(); plt.show()
""")

md("""
## 22 · ประมาณ PSF ด้วย optimisation

ไม่รู้ σ ของ blur: ลองกู้ด้วย σ หลายค่า แล้วเลือกค่าที่ภาพที่กู้ได้ "คมที่สุด" ตาม cost ที่วัดได้โดยไม่ใช้ภาพต้นฉบับ
cost = ผลรวมของขนาด gradient ÷ รากของผลรวมกำลังสอง · ต่ำเมื่อ gradient กระจุกที่ขอบ
""")
code("""
from scipy.optimize import minimize_scalar

def wiener_float(img, sigma, K=1e-3, pad=32):
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101).astype(np.float64)
    fy = np.fft.fftfreq(p.shape[0])[:, None]; fx = np.fft.fftfreq(p.shape[1])[None, :]
    H = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(p[:, :, c]) * H / (H ** 2 + K))) for c in range(3)], 2)[pad:-pad, pad:-pad]

def cost(sigma, img):
    g = wiener_float(img, sigma).mean(axis=2)              # ยังไม่ตัดค่าเข้า 0-255
    mag = np.hypot(np.diff(g, axis=1)[:-1], np.diff(g, axis=0)[:, :-1])
    return mag.sum() / np.sqrt((mag ** 2).sum())

img = blurred                                              # ลองเปลี่ยน: cv2.imread("../02_lab/data/taj_blur_s3.png") หรือ taj_blur_noise.png
res = minimize_scalar(cost, bounds=(0.5, 5), method="bounded", args=(img,), options={"xatol": 0.01})
print(f"sigma ที่ประมาณได้ = {res.x:.2f}   (เรียก Wiener {res.nfev} ครั้ง)")
show([img, wiener(img, res.x, 0.001)], ["ภาพเบลอ", f"Wiener ด้วย sigma ที่ประมาณ {res.x:.2f}"])
""")

md("""
---
จบ notebook ทฤษฎี · ไปที่ `../02_lab/README.md` แล้วเริ่มขั้นที่ 1 ของการทดลอง
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=1200, kernel_name="python3").preprocess(nb, {"metadata": {"path": THEORY}})
out = os.path.join(THEORY, "theory.ipynb")
nbf.write(nb, out)
print("wrote", os.path.normpath(out), "cells:", len(cells))

## แอปพลิเคชัน 4 — ตรวจรอยร้าวบนเปลือกไข่

> **โจทย์:** จะระบุตำแหน่งรอยร้าวบนไข่ในภาพ `cegg.jpg` และประมาณความยาวของรอยที่มองเห็นในหน่วยพิกเซล (px) ได้อย่างไร?

Notebook: [notebooks/app4_cracked_egg.ipynb](notebooks/app4_cracked_egg.ipynb) · สไลด์: {{deck.app4_link}}

**แผนที่ของบท** (จับคู่หัวข้อของเอกสารนี้กับหัวข้อในโน้ตบุ๊ก)

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A4.0 เตรียมเครื่องมือ | `## A4.0 เตรียมเครื่องมือ` | เวอร์ชันของ OpenCV และ NumPy | แสดงภาพด้วย `show` |
| A4.1 อ่านภาพและกำหนดสิ่งที่จะตรวจ | `## A4.1 อ่านภาพและกำหนดสิ่งที่จะตรวจ` | ดูภาพต้นฉบับและอ่านขนาดภาพ | อ่านไฟล์ด้วย `cv2.imread` |
| A4.2 ขั้นที่ 1 แยกไข่ด้วยสีและหดขอบ | `## A4.2 ขั้นที่ 1 แยกไข่ด้วยสีและหดขอบ (บทที่ 2, 4, 9, 12 และ 13)` | เทียบพื้นที่ไข่ก่อนและหลังหดขอบ | เลือกพิกเซลด้วย `cv2.threshold` และหดขอบด้วย `cv2.erode` |
| A4.3 ขั้นที่ 2 เน้นร่องสีเข้มด้วย Black-Hat | `## A4.3 ขั้นที่ 2 เน้นร่องสีเข้มด้วย Black-Hat (บทที่ 4, 8 และ 12)` | ดูร่องมืดที่ปรากฏเป็นเส้นสว่าง | ถมร่องและหาผลต่างด้วย `cv2.morphologyEx` |
| A4.4 ขั้นที่ 3 หาขอบ กรองชิ้นส่วน และประมาณความยาว | `## A4.4 ขั้นที่ 3 หาขอบ กรองชิ้นส่วน และประมาณความยาว (บทที่ 8, 9, 11, 12 และ 13)` | นับชิ้นจากขอบและประมาณความยาวจากบริเวณร่อง | หาขอบด้วย `cv2.Canny` และวัดเส้นรอบรูปด้วย `cv2.arcLength` |
| A4.5 ขั้นที่ 4 วาดผลบนภาพต้นฉบับ | `## A4.5 ขั้นที่ 4 วาดผลบนภาพต้นฉบับ (บทที่ 7)` | ดูขอบที่ตรวจพบบนภาพต้นฉบับ | วาดกรอบด้วย `cv2.rectangle` |
| A4.6 สรุปผลลัพธ์ | `## A4.6 สรุปผลลัพธ์` | เทียบตำแหน่งและความหมายของค่าที่วัดได้กับภาพต้นฉบับ | อ่านผลจากขั้นก่อนหน้า |
| A4.7 ผลของการตัดแต่ละขั้น | `## A4.7 ผลของการตัดแต่ละขั้น` | เทียบผลเมื่อเปลี่ยนวิธีเลือกไข่หรือใช้พื้นที่ตรวจเต็มฟอง | แบ่งกลุ่มด้วย `cv2.threshold` และนับพิกเซลด้วย `cv2.countNonZero` |
| A4.8 กรณีที่วิธีนี้ล้มเหลว | `## A4.8 กรณีที่วิธีนี้ล้มเหลว` | ดูพื้นที่ตรวจและขอบที่พบเมื่อเติมสัญญาณรบกวน | สุ่มค่าสัญญาณรบกวนด้วย `rng.normal` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | วิธีตรวจเมื่อเงาติดมากับไข่หรือพบขอบเกิน | — |
| ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | ภาพที่วาดผล จำนวนชิ้น และความยาวรอยโดยประมาณ | `inspect_egg` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | ทดลองเปลี่ยนขนาด kernel และตรวจไข่หลังถมรอย | `cv2.GaussianBlur`, `inspect_egg` |
| (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์ผลวัดจากภาพต้นฉบับและภาพทดสอบ | `json.dump` |

### A4.0 เตรียมเครื่องมือ

การเทียบภาพระหว่างขั้นต้องใช้ลำดับช่องสีและสเกลความสว่างที่ตรงกัน โน้ตบุ๊กใช้ OpenCV ประมวลผลภาพ ใช้ NumPy จัดการอาร์เรย์ และใช้ Matplotlib แสดงภาพ ตั้งตำแหน่งของไฟล์ภาพ โฟลเดอร์ผล และไฟล์เก็บตัวเลขโดยอ้างจากโฟลเดอร์โน้ตบุ๊ก

```python
import os
import json

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_DIR = "../../images"
OUTPUT_DIR = "../images/results"
RESULT_FILE = "../results/app4.json"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(RESULT_FILE), exist_ok=True)
```

ฟังก์ชัน `show` จัดภาพตามจำนวนคอลัมน์ที่กำหนด ภาพสีจาก OpenCV เรียงช่องน้ำเงิน เขียว แดง (BGR) จึงใช้ `cvtColor` สลับเป็นแดง เขียว น้ำเงิน (RGB) ก่อนแสดง ส่วนภาพช่องเดียวใช้ `cmap` เลือกตารางสีและ `vmax` กำหนดค่าสูงสุดของสเกล

```python
print(f"OpenCV {cv2.__version__} | NumPy {np.__version__}")
```

ผลรันแสดงเวอร์ชันของทั้งสองไลบรารี เมื่อเทียบภาพช่องเดียวในบทนี้ `show` ใช้สเกลสีเทา 0–255 และบันทึกรูปรวมเมื่อระบุ `save`

### A4.1 อ่านภาพและกำหนดสิ่งที่จะตรวจ

ก่อนหาขอบด้วยโปรแกรม ให้เปิดภาพต้นฉบับเพื่อดูว่ารอยใดอยู่บนเปลือกไข่ `imread` อ่านภาพเป็นอาร์เรย์ ส่วน `shape[:2]` ให้ความสูงก่อนความกว้าง จำนวนพิกเซลจึงหาได้จากความกว้างคูณความสูง เช่น ภาพกว้าง 3 พิกเซล สูง 2 พิกเซล มี $3\times2=6$ พิกเซล

```python
image_path = os.path.join(IMAGE_DIR, "cegg.jpg")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"อ่านไฟล์ภาพไม่ได้ที่ {image_path}")
height, width = img.shape[:2]
print("ตัวอย่าง 3 × 2 =", 3 * 2, "พิกเซล")
print(f"ภาพต้นฉบับ {width} × {height} = {width * height:,} พิกเซล")
```

ภาพต้นฉบับกว้าง {{app4.image_width}} พิกเซล สูง {{app4.image_height}} พิกเซล ในโน้ตบุ๊ก เซลล์อ่านภาพของ A4.1 ใช้ `show` จาก A4.0 แสดงภาพไข่ ส่วนใน README ให้ดูแผง Original ใน A4.2 สังเกตเส้นเข้มที่แตกแขนงและส่วนกะเทาะบริเวณกลางค่อนไปทางขวาของฟองไข่ แล้วเทียบกับเงาเข้มใต้ไข่

#### ภาพรวมของ pipeline

Pipeline คือลำดับที่ส่งผลจากขั้นหนึ่งไปใช้ในขั้นถัดไป สำหรับภาพนี้มีสี่ขั้น

1. ใช้สีเลือกฟองไข่แล้วหดขอบพื้นที่ตรวจเพื่อกันเงาและขอบไข่ออก
2. เน้นร่องสีเข้มบนผิวไข่ที่มีความสว่างไล่ระดับ
3. ใช้ขอบที่ตรวจพบเพื่อนับชิ้นส่วนและหากรอบล้อม แล้วใช้บริเวณร่องเพื่อประมาณความยาว
4. วาดขอบและกรอบบนภาพต้นฉบับเพื่อเทียบตำแหน่งกับรอยที่เห็นด้วยตา

### A4.2 ขั้นที่ 1 แยกไข่ด้วยสีและหดขอบ (บทที่ 2, 4, 9, 12 และ 13)

สีช่วยแยกเปลือกไข่สีน้ำตาลแดงออกจากเงาสีเทา ในปริภูมิสี Lab ช่อง $L$ บอกความสว่าง ช่อง $a$ แทนแกนเขียว–แดง และช่อง $b$ แทนแกนน้ำเงิน–เหลือง สำหรับภาพ 8 บิต ค่า $a$ ใกล้ 128 เป็นกลางตามแกนนี้ และค่าที่สูงขึ้นไปทางแดง

วิธี Otsu เลือกเกณฑ์ $T$ ให้ความแปรปรวนภายในกลุ่มเมื่อถ่วงน้ำหนักตามขนาดกลุ่มต่ำที่สุด `threshold` คืนทั้งเกณฑ์และ mask ซึ่งเป็นภาพที่ใช้ทำเครื่องหมายพิกเซลที่เลือก ให้ $a(y,x)$ เป็นค่าช่อง $a$ ที่แถว $y$ คอลัมน์ $x$ แล้วสร้าง mask ดิบตามสูตร

$$\mathrm{raw\_mask}(y,x)=\begin{cases}255 & a(y,x)>T\\0 & a(y,x)\le T\end{cases} \tag{A4.1}$$

`getStructuringElement` สร้าง kernel หรือชุดตำแหน่งเพื่อนบ้านรูปวงรีขนาด $11\times11$ พิกเซล ใช้ `morphologyEx` ทำ closing (ขยายแล้วหด) เพื่ออุดช่องว่างเล็ก ตามด้วย opening (หดแล้วขยาย) เพื่อตัดจุดเล็ก `findContours` หาชุดจุดตามขอบวัตถุที่เรียกว่า contour โดย `RETR_EXTERNAL` เลือกเฉพาะขอบนอกและ `CHAIN_APPROX_SIMPLE` เก็บจุดปลายของช่วงตรง

เลือกชิ้นที่มีพื้นที่มากที่สุดจาก `contourArea` แล้วใช้ `drawContours` ระบายภายในให้เต็ม จากนั้น `erode` เก็บเฉพาะตำแหน่งที่ kernel วงรี $15\times15$ วางได้เต็มพื้นที่สีขาว ระยะจากกลางวงรีถึงปลายตามแกนนอนคือ $(15-1)/2=7$ พิกเซล ใช้ `countNonZero` (บทที่ 4 หัวข้อ 4.4) นับพิกเซลที่มีค่าไม่เป็นศูนย์ในพื้นที่ที่เหลือ

```python
def clean_egg_mask(raw_mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    egg_mask = np.zeros_like(raw_mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(egg_mask, [largest], -1, 255, -1)
    erosion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    interior = cv2.erode(egg_mask, erosion_kernel)
    return egg_mask, interior


def segment_egg(bgr):
    a_channel = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    mode = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    T, raw_mask = cv2.threshold(a_channel, 0, 255, mode)  # สูตร (A4.1)
    egg_mask, interior = clean_egg_mask(raw_mask)
    return a_channel, T, raw_mask, egg_mask, interior


a_channel, T, raw_mask, egg_mask, interior = segment_egg(img)
egg_pixels = cv2.countNonZero(egg_mask)
interior_pixels = cv2.countNonZero(interior)
```

![ภาพต้นฉบับ ช่องสีเขียว–แดง พื้นที่ไข่ที่เติมเต็ม และพื้นที่ตรวจหลังหดขอบ](images/results/app4_egg_segmentation.png)

ในช่อง Original มีเงาใต้ไข่ ส่วนบริเวณสีขาวในช่อง Egg mask ครอบฟองไข่ ช่อง Interior มีพื้นที่สีขาวเล็กลง เพราะแถบริมไข่ถูกตัดออก เกณฑ์ Otsu คือ $T={{app4.lab_a_otsu_threshold}}$ ที่แถว 200 คอลัมน์ 341 ค่า $a$ สูงกว่าเกณฑ์ จึงเลือกพิกเซลนั้น พื้นที่ไข่ที่เติมเต็มมี {{app4.egg_mask_px:,d}} พิกเซล เมื่อหดขอบแล้วเหลือ {{app4.egg_eroded_px:,d}} พิกเซลสำหรับตรวจรอย

### A4.3 ขั้นที่ 2 เน้นร่องสีเข้มด้วย Black-Hat (บทที่ 4, 8 และ 12)

บนผิวไข่ที่มีความสว่างไล่ระดับ ให้เทียบร่องมืดกับผิวใกล้เคียง `gray` คือภาพระดับเทา และ `closed` คือภาพหลังทำ closing ด้วย kernel วงรี $13\times13$ พิกเซล ร่องที่แคบกว่า kernel มีโอกาสถูกถม ขณะที่ผิวรอบร่องเปลี่ยนค่าน้อย ผลต่างที่เรียกว่า Black-Hat จึงคำนวณได้จาก

$$\mathrm{blackhat}(y,x)=\mathrm{closed}(y,x)-\mathrm{gray}(y,x) \tag{A4.2}$$

ตัวอย่างคำนวณด้วยมือ ถ้าค่าหลัง closing เป็น 149 และค่าระดับเทาเดิมเป็น 54 ผลต่างคือ $149-54=95$ โค้ดใช้ `MORPH_BLACKHAT` คำนวณผลต่างนี้ แล้วใช้ `bitwise_and` กับภาพเดียวกันและระบุ `mask=interior` เพื่อเก็บค่าเฉพาะพื้นที่ตรวจ เกณฑ์มากกว่า 15 ใช้เลือกพิกเซลร่องสำหรับวัดความยาวในขั้นถัดไป

```python
def enhance_grooves(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)  # สูตร (A4.2)
    return closed, blackhat


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
closed, blackhat = enhance_grooves(gray)
blackhat_egg = cv2.bitwise_and(blackhat, blackhat, mask=interior)
blackhat_max = int(blackhat_egg.max())
groove_pixels = int(np.count_nonzero(blackhat_egg > 15))
```

![ภาพระดับเทา ภาพหลังถมร่อง ผลต่าง Black-Hat และผลต่างภายในพื้นที่ตรวจ](images/results/app4_blackhat.png)

ทุกแผงตัดบริเวณรอบไข่ สองแผงขวาใช้ `cv2.normalize` ยืดช่วงเป็น 0–255 แล้วใช้รากที่สองเพิ่มความสว่างของร่องจางเพื่อแสดงผลเท่านั้น เทียบรอยเข้มในช่องแรกกับตำแหน่งเดิมหลัง closing แล้วดูเส้นสว่างที่ตำแหน่งนั้นในช่องขวาสุด แนวขอบนอกไข่ที่ยังเห็นในช่อง Black-Hat ถูกกันออกเมื่อจำกัดพื้นที่ตรวจ ค่าสูงสุดภายในพื้นที่ตรวจคือ {{app4.blackhat_max}} และมี {{app4.blackhat_gt15_px}} พิกเซลที่มีค่ามากกว่า 15

### A4.4 ขั้นที่ 3 หาขอบ กรองชิ้นส่วน และประมาณความยาว (บทที่ 8, 9, 11, 12 และ 13)

**หาขอบเพื่อนับชิ้นและหากรอบ** Canny ใช้เกณฑ์สูง 90 ระบุขอบที่ชัด และเกณฑ์ต่ำ 30 เพื่อเก็บขอบที่อ่อนกว่าหากเชื่อมกับขอบชัด จำกัดผลด้วยพื้นที่ตรวจอีกครั้ง แล้วทำ closing ด้วย kernel สี่เหลี่ยม $3\times3$ เพื่อเชื่อมช่วงขาดสั้น ๆ `arcLength` ที่ระบุ `True` รวมระยะจากจุดสุดท้ายกลับไปจุดแรก เก็บ contour ภายนอกที่มีเส้นรอบรูปตั้งแต่ 15 px แล้วใช้พื้นที่ของชิ้นที่เก็บมาเลือกพิกเซลจากขอบ Canny เดิม

**วัดความยาวตามร่อง** ร่องหนึ่งอาจให้ขอบ Canny ทั้งสองด้าน ทางวัดความยาวจึงเริ่มจากบริเวณที่ Black-Hat มากกว่า 15 โดยตรง แล้วเก็บ contour ที่มีพื้นที่ตั้งแต่ 10 px² ให้ $M$ เป็นจำนวนชิ้นที่ผ่านเกณฑ์พื้นที่ และ $P_i$ เป็นเส้นรอบรูปของชิ้นที่ $i$ แถบยาวแคบมีขอบยาวสองด้านใกล้เคียงกัน จึงประมาณความยาวรวมตามแนวร่อง $L_{\rm est}$ ได้จาก

$$L_{\rm est}=\frac{1}{2}\sum_{i=1}^{M}P_i \tag{A4.3}$$

ตัวอย่างแถบสี่เหลี่ยมยาว 18 px กว้าง 3 px มีเส้นรอบรูป $2(18+3)=42$ px ค่าประมาณ $42/2=21$ px เกินความยาวตามแกนอยู่ 3 px เพราะรวมขอบที่ปลายด้วย สูตรจึงมีข้อจำกัดเมื่อใช้กับบริเวณกะเทาะที่กว้าง

```python
def detect_edges(grooves, search_mask):
    edges = cv2.Canny(grooves, 30, 90)
    edges = cv2.bitwise_and(edges, edges, mask=search_mask)
    kernel = np.ones((3, 3), np.uint8)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [contour for contour in contours if cv2.arcLength(contour, True) >= 15]
    selected = np.zeros_like(edges)
    cv2.drawContours(selected, valid, -1, 255, -1)
    filtered = cv2.bitwise_and(edges, edges, mask=selected)
    return edges, contours, valid, filtered
```

นับพิกเซลขอบก่อนและหลังกรอง แล้วรวมเส้นรอบรูปของชิ้นที่ผ่านเกณฑ์ทาง Canny

```python
edges, contours, valid_cracks, filtered = detect_edges(blackhat_egg, interior)
raw_edge_pixels = cv2.countNonZero(edges)
edge_pixels = cv2.countNonZero(filtered)
total_arc = sum(cv2.arcLength(contour, True) for contour in valid_cracks)
```

อีกทางหนึ่ง โค้ดใช้ `threshold` แยกเนื้อร่องสำหรับสูตร (A4.3) ส่วนกรอบรวมใช้ `vstack` รวมจุดจากชิ้นทาง Canny แล้วใช้ `boundingRect` หามุมซ้ายบน $(x,y)$ ความกว้าง $w$ และความสูง $h$

```python
_, groove_mask = cv2.threshold(blackhat_egg, 15, 255, cv2.THRESH_BINARY)
groove_contours, _ = cv2.findContours(groove_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
groove_parts = [contour for contour in groove_contours if cv2.contourArea(contour) >= 10]
P = [cv2.arcLength(contour, True) for contour in groove_parts]
M = len(groove_parts)
L_est = sum(P) / 2  # สูตร (A4.3): L_est = sum(P) / 2
```

```python
x, y, w, h = cv2.boundingRect(np.vstack(valid_cracks))
pad = 25
```

![ผลเน้นร่อง ขอบก่อนและหลังกรอง และภาพขยายของรอยที่ตรวจพบ](images/results/app4_crack_canny.png)

ทั้งสี่แผงขยายกรอบรอยเดียวกัน เผื่อด้านละ 25 px แผงแรกยืดความสว่าง คู่กลางขยายเส้นด้วย `cv2.dilate` เพื่อแสดงผลเท่านั้น ในภาพขวาสุด เส้นสีเขียวตามแนวแตกแขนงและขอบส่วนกะเทาะ ก่อนกรองพบขอบ Canny {{app4.canny_raw_edge_px}} พิกเซล หลัง closing มี {{app4.raw_crack_contours}} contour และผ่านเกณฑ์เส้นรอบรูป {{app4.valid_crack_components}} ชิ้น จึงเก็บพิกเซลขอบเดิมไว้ {{app4.crack_edge_px}} พิกเซล เส้นรอบรูปรวมของชิ้นทาง Canny คือ {{app4.crack_total_arc_px:.4f}} px ส่วนค่าประมาณจากครึ่งเส้นรอบรูปรวมทาง Black-Hat คือ {{app4.crack_bh_est_len_px:.4f}} px กรอบที่ครอบชิ้นทาง Canny คือ $(x,y,w,h)=({{app4.crack_bbox_x}},{{app4.crack_bbox_y}},{{app4.crack_bbox_w}},{{app4.crack_bbox_h}})$

ในการบ้านข้อ 5 ค่า {{hw5.crack_contour_perimeter_px:.1f}} px วัดเส้นรอบรูปเต็มของบริเวณที่การบ้านคัดได้ ส่วนสูตร (A4.3) ในแอปนี้ใช้ครึ่งหนึ่งของเส้นรอบรูปรวมของบริเวณร่องที่คัดด้วย Black-Hat

### A4.5 ขั้นที่ 4 วาดผลบนภาพต้นฉบับ (บทที่ 7)

เพื่อให้ผู้ตรวจเทียบตำแหน่งได้ ให้คัดลอกภาพต้นฉบับ ระบายพิกเซลขอบที่ผ่านการกรองเป็นสีเขียว ใช้ `rectangle` วาดกรอบสีแดง และใช้ `putText` เขียนจำนวนชิ้นกับจำนวนพิกเซลขอบบนภาพสำเนา

กรอบที่วัดได้คือ $(x,y,w,h)=({{app4.crack_bbox_x}},{{app4.crack_bbox_y}},{{app4.crack_bbox_w}},{{app4.crack_bbox_h}})$ เมื่อนับพิกเซลแรกที่ $(x,y)$ ด้วย พิกเซลขวาล่างจึงอยู่ที่ $({{app4.crack_bbox_x}}+{{app4.crack_bbox_w}}-1,\,{{app4.crack_bbox_y}}+{{app4.crack_bbox_h}}-1)$ กรอบสำหรับแสดงผลเผื่อออกไปอีกด้านละ 6 px เพื่อให้เห็นขอบสีเขียวชัด

```python
overlay = img.copy()
overlay[filtered > 0] = (0, 255, 0)
right = x + w - 1
bottom = y + h - 1
margin = 6
top_left = (x - margin, y - margin)
bottom_right = (right + margin, bottom + margin)
cv2.rectangle(overlay, top_left, bottom_right, (0, 0, 255), 2)
label = f"{len(valid_cracks)} parts, {edge_pixels} edge pixels"
cv2.putText(overlay, label, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 200), 3, cv2.LINE_AA)
```

![ภาพต้นฉบับเทียบกับภาพที่ระบายขอบสีเขียวและตีกรอบบริเวณเสียหาย](images/results/app4_final_overlay.png)

เทียบรอยบนไข่ในภาพซ้ายกับเส้นสีเขียวในภาพขวา กรอบสีแดงล้อมบริเวณเสียหายกลางค่อนไปทางขวาของฟองไข่ ส่วนเงาใต้ไข่อยู่นอกกรอบ พิกัดที่รายงานมาจากกรอบก่อนเผื่อขอบ

### A4.6 สรุปผลลัพธ์

อ่านภาพคู่ใน A4.5 ประกอบกับค่าที่วัดได้ โดยแยกจำนวนฟองไข่ที่เห็นรอยออกจากจำนวนชิ้นที่ผ่านเกณฑ์ของโปรแกรม

| สิ่งที่ตรวจ | สิ่งที่เห็นในภาพต้นฉบับ | ผลจากโปรแกรม |
|---|---|---|
| ไข่ที่เห็นรอยร้าว | เห็นรอยแตกแขนงบนฟองไข่ | พบขอบรอยบนฟองเดียวกัน |
| พื้นที่ไข่และพื้นที่ตรวจ | มองเห็นขอบเปลือกไข่เหนือเงา | พื้นที่ไข่ {{app4.egg_mask_px:,d}} พิกเซล หลังหดขอบเหลือ {{app4.egg_eroded_px:,d}} พิกเซล |
| ชิ้นส่วนของรอย | รอยต่อกันและมีส่วนกะเทาะ การนับชิ้นขึ้นกับเกณฑ์ | จาก {{app4.raw_crack_contours}} contour หลัง closing ผ่านเกณฑ์ {{app4.valid_crack_components}} ชิ้น |
| ขอบที่วัดทาง Canny | เห็นแนวขอบ แต่การนับพิกเซลต้องใช้ภาพขอบ | เก็บขอบ {{app4.crack_edge_px}} พิกเซล เส้นรอบรูปรวม {{app4.crack_total_arc_px:.4f}} px |
| ความยาวตามแนวร่อง | ภาพไม่มีเส้นอ้างอิงที่ลากตามร่อง | ประมาณ {{app4.crack_bh_est_len_px:.4f}} px จาก Black-Hat |
| ตำแหน่งความเสียหาย | กลางค่อนไปทางขวาของฟองไข่ | กรอบ $(x,y,w,h)=({{app4.crack_bbox_x}},{{app4.crack_bbox_y}},{{app4.crack_bbox_w}},{{app4.crack_bbox_h}})$ |

ตำแหน่งที่โปรแกรมพบตรวจสอบกับภาพได้ ส่วนการคำนวณความคลาดเคลื่อนของความยาวต้องมีเส้นอ้างอิงสำหรับภาพนี้

### A4.7 ผลของการตัดแต่ละขั้น

ทดสอบกับภาพต้นฉบับสองกรณี กรณีแรกเปลี่ยนจากสีเป็นความสว่าง ใช้ Otsu บนภาพระดับเทากับ `THRESH_BINARY_INV` เพื่อเลือกด้านมืด เช่น ถ้าเกณฑ์เป็น 100 ค่า 80 จะให้ 255 ส่วนค่า 120 จะให้ 0 เทียบ mask ดิบก่อน แล้วทำความสะอาด เติมชิ้นใหญ่ที่สุด และหดขอบด้วยฟังก์ชันเดียวกันจาก A4.2 นำพื้นที่ตรวจไปจำกัดร่อง Black-Hat และใช้เกณฑ์กรองขอบเดิมจาก A4.4

กรณีที่สองเปลี่ยนเฉพาะพื้นที่ตรวจ ใช้ไข่เต็มฟองแทนพื้นที่หลังหดขอบ โดยคงวิธีเน้นร่อง ตรวจขอบ เชื่อมขอบ และกรองชิ้นเดิม จึงเทียบจำนวนพิกเซลที่ขั้นเดียวกันได้

```python
gray_mode = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
gray_T, gray_mask = cv2.threshold(gray, 0, 255, gray_mode)
gray_pixels = cv2.countNonZero(gray_mask)
_, gray_interior = clean_egg_mask(gray_mask)
gray_grooves = cv2.bitwise_and(blackhat, blackhat, mask=gray_interior)
_, _, gray_parts, _ = detect_edges(gray_grooves, gray_interior)
```

```python
full_grooves = cv2.bitwise_and(blackhat, blackhat, mask=egg_mask)
full_edges, _, full_parts, full_filtered = detect_edges(full_grooves, egg_mask)
full_edge_pixels = cv2.countNonZero(full_edges)
full_filtered_pixels = cv2.countNonZero(full_filtered)
```

![ผลเลือกไข่จากความสว่างเทียบกับสี และขอบที่พบเมื่อหดขอบเทียบกับใช้ไข่เต็มฟอง](images/results/app4_ablation_why.png)

ทั้งสี่แผงตัดกรอบรอบไข่เดียวกัน สองแผงขวาขยายเส้นเพื่อแสดงผลเท่านั้น จำนวนชิ้นและพิกเซลมาจากผลก่อนขยายเส้นแสดงผล

ช่องซ้ายสุดเป็น mask ดิบจากระดับเทา เกณฑ์ {{app4.failure_gray_otsu_t}} เลือก {{app4.failure_gray_egg_px:,d}} พิกเซล โดยติดเงาใต้ไข่และขาดส่วนสว่างบนเปลือก ช่องถัดไปเป็น mask ดิบจากช่อง $a$ ที่เกณฑ์ {{app4.lab_a_otsu_threshold}} ซึ่งเห็นรูปร่างไข่เต็มกว่า เมื่อใช้แต่ละ mask ผ่านขั้นทำความสะอาด หดขอบ และตรวจรอยเหมือนกัน พบชิ้นที่ผ่านเกณฑ์ {{app4.failure_gray_valid_cnts}} ชิ้นจากระดับเทา และ {{app4.valid_crack_components}} ชิ้นจากช่อง $a$

| พื้นที่ตรวจ | พิกเซลขอบก่อนกรอง | พิกเซลขอบหลังกรอง | ชิ้นที่ผ่านเกณฑ์ |
|---|---:|---:|---:|
| หดขอบแล้ว | {{app4.canny_raw_edge_px}} | {{app4.crack_edge_px}} | {{app4.valid_crack_components}} |
| เต็มฟอง | {{app4.failure_no_erode_edge_px}} | {{app4.failure_no_erode_filtered_edge_px}} | {{app4.failure_no_erode_valid_cnts}} |

ดูแนวโค้งรอบนอกของไข่ที่เพิ่มขึ้นในช่องขวาสุด เมื่อขยายพื้นที่ตรวจไปถึงขอบไข่ ทั้งจำนวนพิกเซลขอบก่อนกรองและจำนวนชิ้นหลังกรองเพิ่มขึ้น

### A4.8 กรณีที่วิธีนี้ล้มเหลว

เมื่อภาพมีสัญญาณรบกวน จุดที่โปรแกรมเลือกเป็นเปลือกไข่อาจเปลี่ยนไป ทดลองเติม Gaussian noise ซึ่งเป็นค่าสุ่มจากการแจกแจงปกติแยกตามพิกเซลและช่องสี ค่าเฉลี่ยเป็นศูนย์และส่วนเบี่ยงเบนมาตรฐาน $\sigma$ กำหนดขนาดความผันผวน กำหนดค่าเริ่มต้นของเครื่องสุ่ม (seed) เป็น 0 เพียงครั้งเดียว แล้วทดลอง $\sigma=5$ ตามด้วย $\sigma=10$

บวกค่าสุ่มในรูปจำนวนจริง ใช้ `clip` จำกัดช่วง 0–255 ก่อนแปลงกลับเป็นจำนวนเต็ม 8 บิต ตัวอย่างเช่น พิกเซลค่า 250 ที่ได้ค่าสุ่ม $+8$ จะมีค่า $\min(255,250+8)=255$ จากนั้นใช้ฟังก์ชันตรวจชุดเดิมและวัดพื้นที่ mask ก่อนหดขอบ

```python
rng = np.random.default_rng(0)
noise_measurements = {}
noise_panels = []
noise_titles = []
for sigma in [5, 10]:
    noise = rng.normal(0, sigma, img.shape)
    noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    _, _, _, noisy_mask, noisy_interior = segment_egg(noisy_img)
    noisy_gray = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2GRAY)
    _, noisy_blackhat = enhance_grooves(noisy_gray)
    noisy_grooves = cv2.bitwise_and(noisy_blackhat, noisy_blackhat, mask=noisy_interior)
    _, _, noisy_parts, _ = detect_edges(noisy_grooves, noisy_interior)
    mask_pixels = cv2.countNonZero(noisy_mask)
    arc = sum(cv2.arcLength(contour, True) for contour in noisy_parts)
```

![พื้นที่ไข่ที่เลือกและขอบที่ตรวจพบเมื่อเติมสัญญาณรบกวนสองระดับ](images/results/app4_failure_cases.png)

แถวบนที่ $\sigma=5$ ขอบของ mask ขรุขระและขยายจาก {{app4.egg_mask_px:,d}} เป็น {{app4.fail_noise5_egg_mask_px:,d}} พิกเซล ภาพขวาเห็นเส้นสีเขียวที่ขอบนอกไข่ด้วย ตรวจได้ {{app4.fail_noise5_cnts}} ชิ้น เส้นรอบรูปรวม {{app4.fail_noise5_arc:.4f}} px

แถวล่างที่ $\sigma=10$ ช่อง mask เป็นสีขาวเต็มพื้นที่ภายในกรอบเทา ครอบคลุม {{app4.fail_noise10_egg_mask_px:,d}} พิกเซล และพบ {{app4.fail_noise10_cnts}} ชิ้น ภาพขวาเห็น contour กระจายบนพื้นหลัง ความผิดพลาดจึงสังเกตได้ตั้งแต่ขั้นเลือกพื้นที่ไข่

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านภาพสีจากไฟล์ | `image_path` เป็นตำแหน่งไฟล์ | A4.1 |
| `cv2.cvtColor` | สลับลำดับช่องสีหรือแปลงปริภูมิสี | `COLOR_BGR2RGB` สำหรับแสดงผล `COLOR_BGR2LAB` สำหรับเลือกไข่ และ `COLOR_BGR2GRAY` สำหรับวัดความสว่าง | A4.0, A4.2, A4.3, A4.8 |
| `cv2.threshold` | สร้าง mask จากเกณฑ์ตัดสิน | `THRESH_OTSU` เลือกเกณฑ์อัตโนมัติ `THRESH_BINARY` เลือกด้านที่มากกว่าเกณฑ์ และ `THRESH_BINARY_INV` เลือกด้านตรงข้าม | A4.2, A4.4, A4.7 |
| `cv2.getStructuringElement` | สร้าง kernel | `MORPH_ELLIPSE` และขนาดวงรี | A4.2, A4.3 |
| `cv2.morphologyEx` | อุดช่องว่าง ตัดจุดเล็ก หรือเน้นร่องมืด | `MORPH_CLOSE`, `MORPH_OPEN` หรือ `MORPH_BLACKHAT` และ kernel | A4.2–A4.4 |
| `cv2.findContours` | หาจุดตามขอบของชิ้นในภาพขาวดำ | `RETR_EXTERNAL` และ `CHAIN_APPROX_SIMPLE` | A4.2, A4.4 |
| `cv2.contourArea` | วัดพื้นที่ภายใน contour | contour ของไข่หรือบริเวณร่อง | A4.2, A4.4 |
| `cv2.drawContours` | เติมพื้นที่เลือกหรือวาดขอบบนภาพ | `thickness=-1` ระบายเต็ม ส่วน `thickness=3` วาดเส้นขอบหนา 3 พิกเซล | A4.2, A4.4, A4.8 |
| `cv2.erode` | หดพื้นที่ตรวจให้พ้นขอบไข่ | mask ไข่และ kernel วงรี $15\times15$ | A4.2 |
| `cv2.countNonZero` | นับพิกเซลที่ถูกเลือก | mask หรือภาพขอบช่องเดียว | A4.2, A4.4, A4.7, A4.8 |
| `cv2.bitwise_and` | เก็บค่าภาพเฉพาะในพื้นที่เลือก | `mask=` กำหนดพื้นที่ที่ให้คงค่า | A4.3, A4.4, A4.7, A4.8 |
| `cv2.Canny` | ตรวจขอบของร่อง | เกณฑ์ต่ำ 30 และสูง 90 | A4.4 |
| `cv2.arcLength` | วัดเส้นรอบรูปของชิ้น | `closed=True` รวมช่วงที่ปิดกลับไปจุดแรก | A4.4, A4.8 |
| `cv2.boundingRect` | หากรอบสี่เหลี่ยมที่ครอบทุกชิ้น | จุดจากทุก contour ที่ผ่านเกณฑ์ทาง Canny | A4.4 |
| `cv2.rectangle` | วาดกรอบล้อมบริเวณเสียหาย | มุมซ้ายบนและขวาล่างหลังเผื่อขอบ สี และความหนา | A4.5 |
| `cv2.putText` | เขียนจำนวนชิ้นและพิกเซลขอบ | ข้อความ พิกัดเริ่มต้น แบบอักษร และขนาด | A4.5 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| เงาใต้ไข่ติดมากับ mask | เลือกจากความสว่างหรือเลือกด้านของเกณฑ์ผิด | ตรวจว่า Otsu รับช่อง $a$ ของ Lab และเลือกค่า $a>T$ |
| พบชิ้นส่วนเพิ่มรอบขอบไข่ | พื้นที่ตรวจรวมแถบริมไข่ | ใช้ mask ที่หดขอบแล้วทั้งกับภาพ Black-Hat ก่อนเข้า Canny และกับขอบที่ Canny คืนมา |
| สับสนระหว่างเส้นรอบรูปกับความยาวร่อง หรือรายงานเป็นมิลลิเมตรทันที | ขอบของร่องมีได้ทั้งสองด้าน และพิกัดภาพวัดเป็นพิกเซล | ใช้ค่าประมาณจากบริเวณร่องตามสูตร (A4.3) ระบุหน่วย px การแปลงเป็นมิลลิเมตรต้องมีมาตราส่วนของภาพ |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้จากโฟลเดอร์โน้ตบุ๊กได้โดยลำพัง `inspect_egg` รับภาพ BGR แล้วคืนภาพที่วาดผล จำนวนชิ้นที่ผ่านเกณฑ์ทาง Canny และความยาวร่องโดยประมาณ ฟังก์ชันวาดกรอบเมื่อมีชิ้นที่ผ่านเกณฑ์ ส่วนบรรทัดท้ายของเซลล์สลับช่องสีเป็น RGB ก่อนแสดงภาพผลด้วย Matplotlib

```python
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = os.path.join("../../images", "cegg.jpg")

def inspect_egg(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    a_channel = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    _, raw = cv2.threshold(a_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    outer = cv2.RETR_EXTERNAL
    simple = cv2.CHAIN_APPROX_SIMPLE
    eggs, _ = cv2.findContours(opened, outer, simple)
    mask = np.zeros_like(gray)
    if eggs:
        cv2.drawContours(mask, [max(eggs, key=cv2.contourArea)], -1, 255, -1)
    interior = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    grooves = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    grooves = cv2.bitwise_and(grooves, grooves, mask=interior)
    edges = cv2.Canny(grooves, 30, 90)
    edges = cv2.bitwise_and(edges, edges, mask=interior)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(joined, outer, simple)
    parts = [part for part in contours if cv2.arcLength(part, True) >= 15]
    _, bands = cv2.threshold(grooves, 15, 255, cv2.THRESH_BINARY)
    outlines, _ = cv2.findContours(bands, outer, simple)
    L_est = sum(cv2.arcLength(band, True) for band in outlines if cv2.contourArea(band) >= 10) / 2
    selected = cv2.drawContours(np.zeros_like(gray), parts, -1, 255, -1)
    marked = bgr.copy()
    marked[(edges > 0) & (selected > 0)] = (0, 255, 0)
    if parts:
        x, y, w, h = cv2.boundingRect(np.vstack(parts))
        cv2.rectangle(marked, (x - 6, y - 6), (x + w + 5, y + h + 5), (0, 0, 255), 2)
    return marked, len(parts), L_est

sample = cv2.imread(image_path)
if sample is None:
    raise FileNotFoundError(f"อ่านไฟล์ภาพไม่ได้ที่ {image_path}")
marked, part_count, length_px = inspect_egg(sample)
print(f"ตรวจพบ {part_count} ชิ้น | ความยาวประมาณ {length_px:.4f} px")
plt.imshow(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

ผลที่พิมพ์คือ `ตรวจพบ {{app4.valid_crack_components}} ชิ้น | ความยาวประมาณ {{app4.crack_bh_est_len_px:.4f}} px` ตรงกับผลทีละขั้นใน A4.4

### โจทย์ท้ายบท

1. เปลี่ยน kernel ของ Black-Hat จาก $13\times13$ เป็น $5\times5$ และ $25\times25$ เทียบตำแหน่งรอยบางกับบริเวณกะเทาะ แล้วลองใช้ `GaussianBlur` ซึ่งเฉลี่ยค่าพิกเซลกับเพื่อนบ้านเพื่อลดความผันผวน (บทที่ 10) ก่อนแยกช่องสีและก่อนทำ Black-Hat บนภาพที่เติมสัญญาณรบกวน เปรียบเทียบพื้นที่ mask และจำนวนชิ้นกับผลเดิม
2. คัดลอกภาพต้นฉบับ ทดลองใช้ closing ขนาด $21\times21$ ในบริเวณแถว `190:275` และคอลัมน์ `250:380` แล้วแทนที่บริเวณเดิมด้วยการเลือกช่วงอาร์เรย์ (บทที่ 3 และ 12) ตรวจด้วยตาก่อนว่ารอยถูกถมหมดหรือยัง จากนั้นรัน `inspect_egg` ถ้าภาพที่ไม่เห็นรอยยังถูกระบุว่าร้าว ผลนั้นเรียกว่า false positive ให้ย้อนดูว่าขอบใดผ่านเกณฑ์

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์บันทึกตัวเลขท้ายโน้ตบุ๊กรวบรวมค่าจากภาพต้นฉบับและภาพทดสอบไว้ในพจนานุกรม `results` โดยเก็บจำนวนพิกเซลและจำนวนชิ้นเป็นจำนวนเต็ม และปัดค่าความยาวเป็นทศนิยมสี่ตำแหน่ง จากนั้นใช้ `json.dump` เขียนลงไฟล์ `../results/app4.json` ที่กำหนดใน A4.0 เมื่อรันเสร็จ เซลล์จะแสดงจำนวนค่าที่บันทึกและตำแหน่งไฟล์

> **ลองรัน:** เปิด `notebooks/app4_cracked_egg.ipynb` แล้วรันตั้งแต่ A4.0 ถึงหัวข้อสุดท้ายตามลำดับ เมื่อถึงตัวอย่างเต็ม ให้เทียบจำนวนชิ้นและความยาวกับ A4.4

## แอปพลิเคชัน 1 — แยกลูกโป่งรูปหัวใจและนับลูกโป่งตามสี

> **โจทย์:** ในภาพ `balloon.jpg` เราจะแยกหัวใจสีแดงออกจากผนังสีเขียวมิ้นต์ วัดพื้นที่และกรอบล้อมของส่วนที่เลือก แล้วตรวจได้อย่างไรว่าจำนวนลูกโป่งแต่ละสีตรงกับที่เห็นในภาพ?

Notebook: [notebooks/app1_balloons.ipynb](notebooks/app1_balloons.ipynb) · สไลด์: {{deck.app1_link}}

**แผนที่ของบท** (จับคู่หัวข้อของเอกสารนี้กับหัวข้อในโน้ตบุ๊ก)

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A1.0 เตรียมเครื่องมือ | `## A1.0 เตรียมเครื่องมือ` | เวอร์ชันของ OpenCV, NumPy และ Matplotlib | `show`, `cv2.cvtColor` |
| ภาพรวมของ pipeline | `## ภาพรวมของ pipeline` | ลำดับการเลือกพิกเซล วัดขอบ และนับชิ้น | — |
| A1.1 ขั้นที่ 1 อ่านภาพและแยกช่อง HSV | `## A1.1 ขั้นที่ 1 อ่านภาพและแยกช่อง HSV` | ภาพต้นฉบับ ช่องสี และค่าที่อ่านจากผนังกับลูกโป่ง | `cv2.imread`, `cv2.cvtColor`, `cv2.split` |
| A1.2 ขั้นที่ 2 สร้าง mask สีแดงและทำความสะอาด | `## A1.2 ขั้นที่ 2 สร้าง mask สีแดงและทำความสะอาด` | บริเวณสีขาวของแต่ละช่วงสีแดง ก่อนและหลังทำความสะอาด | `cv2.inRange`, `cv2.bitwise_or`, `cv2.morphologyEx` |
| A1.3 ขั้นที่ 3 วัด contour และแยกบริเวณสีแดง | `## A1.3 ขั้นที่ 3 วัด contour และแยกบริเวณสีแดง` | ภาพตัดพื้นหลัง เส้นขอบ กรอบ และขนาดของบริเวณสีแดง | `cv2.findContours`, `cv2.contourArea`, `cv2.boundingRect` |
| A1.4 ขั้นที่ 4 นับลูกโป่งแยกตามสี | `## A1.4 ขั้นที่ 4 นับลูกโป่งแยกตามสี` | ภาพพิกเซลที่เลือกในแต่ละสี และกรอบพร้อมป้ายชื่อ | `count_balloons_by_color` |
| A1.5 สรุปผลลัพธ์เทียบกับจำนวนที่นับด้วยตา | `## A1.5 สรุปผลลัพธ์เทียบกับจำนวนที่นับด้วยตา` | จำนวนที่ตรวจได้เทียบกับที่นับด้วยตา และพื้นที่ชิ้นใหญ่สุด | `sum` |
| A1.6 ผลของการตัดแต่ละขั้น | `## A1.6 ผลของการตัดแต่ละขั้น` | จำนวนขอบของสีแดงและพื้นที่สีขาวเมื่อขยายช่วงสีฟ้า | `cv2.findContours`, `cv2.countNonZero` |
| A1.7 กรณีที่วิธีนี้ล้มเหลว | `## A1.7 กรณีที่วิธีนี้ล้มเหลว` | ผิวที่หลุดเกณฑ์ ขอบที่ล้อมหลายลูก และผลเมื่อภาพมืดลง | `cv2.convertScaleAbs` |
| A1.8 (เสริม) ตรวจชิ้นสีฟ้าด้วยสัดส่วนพื้นที่ทับซ้อน | `## A1.8 (เสริม) ตรวจชิ้นสีฟ้าด้วยสัดส่วนพื้นที่ทับซ้อน` | สัดส่วนพื้นที่อ้างอิงที่แต่ละชิ้นครอบคลุม | `cv2.bitwise_and`, `cv2.countNonZero` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | วิธีตรวจเมื่อเลือกพิกเซลหรือนับชิ้นคลาดเคลื่อน | — |
| ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | ภาพตัดพื้นหลังสีแดง ภาพกรอบ และรายการวัดรายสี | `balloon_pipeline` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | แนวทดลองแยกสีแดงและเปลี่ยนพื้นหลัง | `cv2.watershed`, `cv2.resize` |
| (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์บันทึกค่าที่วัดได้ | `json.dump` |

### A1.0 เตรียมเครื่องมือ

OpenCV ใช้อ่านภาพและประมวลผลพิกเซล NumPy เก็บค่าพิกเซลเป็นอาร์เรย์ ส่วน Matplotlib ใช้วางภาพจากแต่ละขั้นไว้ข้างกัน ฟังก์ชัน `show` ในโน้ตบุ๊กแสดงภาพและบันทึกภาพรวมเมื่อระบุชื่อไฟล์ ภาพสีจาก OpenCV เรียงช่องน้ำเงิน เขียว แดง (BGR) จึงใช้ `cv2.cvtColor` สลับเป็นแดง เขียว น้ำเงิน (RGB) สำหรับแสดงผล ส่วนภาพช่องเดียวใช้ `cmap` เลือกชุดสีและ `vmax` กำหนดค่าสว่างสุดของสเกลแต่ละภาพ

อ่านภาพต้นฉบับจาก `IMAGE_DIR` เก็บภาพผลใน `OUTPUT_DIR` และบันทึกค่าที่วัดได้ใน `RESULT_FILE` โดยอ้างพาธจากโฟลเดอร์โน้ตบุ๊ก

```python
import json
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

IMAGE_DIR = "../../images"
```

ตรวจเวอร์ชันของไลบรารีที่ใช้รัน

```python
print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, Matplotlib {matplotlib.__version__}")
```

### ภาพรวมของ pipeline

Pipeline คือลำดับงานที่นำผลของขั้นหนึ่งไปใช้ในขั้นถัดไป สำหรับภาพลูกโป่งมีสี่ขั้น

1. อ่านภาพแล้วแปลงเป็น HSV ซึ่งแยกชนิดสี ความอิ่มตัว และความสว่างออกจากกัน (บทที่ 4)
2. สร้าง mask ซึ่งเป็นภาพที่ทำเครื่องหมายพิกเซลที่ผ่านเกณฑ์สีแดง นับพิกเซล แล้วปรับรูปร่างส่วนที่เลือกเพื่อลดจุดรบกวน (บทที่ 4, 8 และ 12)
3. หา contour หรือเส้นขอบของบริเวณที่เลือก วัดพื้นที่ วาดกรอบ และใช้ mask ตัดพื้นหลัง (บทที่ 7, 8 และ 13)
4. ทำซ้ำกับช่วงสีของแต่ละกลุ่ม แล้วนับชิ้นที่ผ่านเกณฑ์พื้นที่ (บทที่ 4, 7, 8, 12 และ 13)

### A1.1 ขั้นที่ 1 อ่านภาพและแยกช่อง HSV

การเลือกช่วงสีเริ่มจากเทียบค่าที่ผนังกับค่าบนผิวลูกโป่ง ใช้ `cv2.imread` อ่านภาพ BGR แล้วแปลงเป็น HSV และแยกช่องด้วย `cv2.split` สำหรับภาพจำนวนเต็ม 8 บิตของ OpenCV ชนิดสีหรือ hue ($H$) มีค่าตั้งแต่ 0 ถึง 179 โดยปลายทั้งสองต่อกันเป็นวง ความอิ่มตัวหรือ saturation ($S$) มีค่าตั้งแต่ 0 ถึง 255 ค่าต่ำหมายถึงสีใกล้เทา ความสว่างหรือ value ($V$) อยู่ในช่วง 0 ถึง 255 และหาได้จากช่องที่สว่างที่สุด

$$V=\max(B,G,R) \tag{A1.1}$$

พิกัด $(x,y)$ เริ่มที่มุมซ้ายบน แต่อาร์เรย์เรียกแถวก่อนคอลัมน์ด้วย `[y, x]` ตัวอย่างคำนวณที่ผนัง $(700,30)$ ให้ $V=\max(237,245,198)=245$

```python
image_path = os.path.join(IMAGE_DIR, "balloon.jpg")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"อ่านไฟล์ภาพไม่ได้ที่ {image_path}")

image_height, image_width = img.shape[:2]
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
hue, saturation, value = cv2.split(hsv)
B, G, R = img[30, 700].tolist()
V = max(B, G, R)  # สูตร (A1.1)
```

![ภาพต้นฉบับเทียบกับช่องชนิดสี ความอิ่มตัว และความสว่าง](images/results/app1_hsv_channels.png)

ภาพซ้ายมีขนาด {{app1.image_width}} × {{app1.image_height}} พิกเซล ในช่อง $H$ ผิวสีแดงมีทั้งส่วนสว่างและมืดจัด ส่วนช่อง $S$ แสดงผนังด้านบนเป็นสีเข้ม เมื่ออ่านค่าที่จุดตัวอย่าง ผนังกับลูกโป่งฟ้ามี $H$ ใกล้กัน แต่ผนังมี $S$ ต่ำกว่า จุดบนผิวสีแดงให้ $H$ ที่ปลายคนละด้าน จึงต้องตรวจสีแดงทั้งสองช่วง

### A1.2 ขั้นที่ 2 สร้าง mask สีแดงและทำความสะอาด

`cv2.inRange` ให้พิกเซลสีขาว (255) เมื่อทุกช่องผ่านเกณฑ์รวมปลายช่วง และให้สีดำ (0) เมื่อมีช่องใดหลุดช่วง ให้ $M_1$ เลือก $H$ ช่วง 0–10 และ $M_2$ เลือกช่วง 165–179 ทั้งสองช่วงกำหนด $S\ge80$ เพื่อลดส่วนสีจาง และ $V\ge70$ เพื่อลดส่วนมืด ใช้ `cv2.bitwise_or` รวมพิกเซลที่ผ่านอย่างน้อยหนึ่งช่วงเป็น $M_{\rm raw}$

$$M_{\rm raw}=M_1\mathbin{\mathrm{OR}}M_2 \tag{A1.2}$$

ตัวอย่างที่ $(530,230)$ มี HSV เท่ากับ $(177,184,255)$ ผ่านเฉพาะช่วงปลาย จึงได้ $0\ \mathrm{OR}\ 255=255$

Morphology ปรับรูปร่างส่วนสีขาวโดยใช้หน้าต่างเล็ก ๆ เรียกว่า kernel ในที่นี้ `cv2.getStructuringElement` สร้าง kernel วงรีขนาด $7\times7$ พิกเซลให้เข้ากับขอบโค้ง แล้วใช้ `cv2.morphologyEx` ทำ closing (ขยายแล้วหด) เพื่อปิดช่องว่างเล็ก ๆ ตามด้วย opening (หดแล้วขยาย) เพื่อลดจุดขาวเล็ก ๆ ใช้ `cv2.countNonZero` (บทที่ 4 หัวข้อ 4.4) นับพิกเซลขาวแต่ละขั้น

```python
red_ranges = [((0, 80, 70), (10, 255, 255)), ((165, 80, 70), (179, 255, 255))]
M1 = cv2.inRange(hsv, *red_ranges[0])
M2 = cv2.inRange(hsv, *red_ranges[1])
M_raw = cv2.bitwise_or(M1, M2)  # สูตร (A1.2)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def clean_mask(mask, kernel):
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)


red_clean = clean_mask(M_raw, kernel)
red_stages = [M1, M2, M_raw, red_clean]
red_pixels = [cv2.countNonZero(mask) for mask in red_stages]
```

![สีแดงช่วงต้น ช่วงปลาย ผลรวม และผลหลังทำความสะอาด](images/results/app1_red_mask_ranges.png)

สองภาพซ้ายเลือกคนละส่วนของหัวใจ ช่วงต้นเลือก {{app1.px_red_range1}} พิกเซล ช่วงปลายเลือก {{app1.px_red_range2}} พิกเซล ภาพที่รวมทั้งสองช่วงมี {{app1.px_red_raw}} พิกเซลขาว เทียบกับ {{app1.px_red_clean}} พิกเซลหลังทำความสะอาด สังเกตจุดขาวเล็กทางซ้ายของภาพรวมที่หายไปในภาพขวาสุด

### A1.3 ขั้นที่ 3 วัด contour และแยกบริเวณสีแดง

ใช้ `cv2.findContours` กับ `RETR_EXTERNAL` เพื่อหาขอบนอก และ `CHAIN_APPROX_SIMPLE` เพื่อเก็บจุดปลายของช่วงขอบที่เป็นเส้นตรง `cv2.contourArea` วัดพื้นที่รูปหลายเหลี่ยมภายในขอบนอก รวมส่วนที่เป็นรู หน่วยเป็น px² ส่วนการนับพิกเซลขาวจะเว้นรูเหล่านั้น ฟังก์ชัน `external_contours` คืนขอบนอก และ `large_contours` เก็บขอบที่มีพื้นที่ตั้งแต่ 4,000 px² แล้วเรียงจากใหญ่ไปเล็ก เพื่อวัดเส้นรอบรูปของชิ้นใหญ่สุดด้วย `cv2.arcLength` แบบเส้นปิด

`cv2.boundingRect` คืนมุมซ้ายบน $(x,y)$ ความกว้าง $w$ และความสูง $h$ ของกรอบ เมื่อวาดกรอบด้วย `cv2.rectangle` พิกเซลขวาล่างสุดอยู่ที่

$$(x_{\rm last},y_{\rm last})=(x+w-1,\ y+h-1) \tag{A1.3}$$

เช่น กรอบเริ่มที่ $(10,20)$ กว้าง 4 สูง 3 พิกเซล สิ้นสุดที่ $(13,22)$ ใช้ `cv2.bitwise_and` คัดสีต้นฉบับเฉพาะพิกเซลที่ mask เลือก ส่วน `cv2.drawContours` วาดขอบบนสำเนาภาพเพื่อให้เทียบกับตำแหน่งลูกโป่งได้

```python
min_area = 4000


def external_contours(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def large_contours(contours, min_area):
    kept = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
    return sorted(kept, key=cv2.contourArea, reverse=True)


def last_pixel(x, y, w, h):
    return x + w - 1, y + h - 1  # สูตร (A1.3)


print("Example last pixel:", last_pixel(10, 20, 4, 3))
red_contours = external_contours(red_clean)
red_kept = large_contours(red_contours, min_area)
largest_red = red_kept[0]
red_area = cv2.contourArea(largest_red)
red_perimeter = cv2.arcLength(largest_red, True)
red_box = cv2.boundingRect(largest_red)
x, y, w, h = red_box
red_cutout = cv2.bitwise_and(img, img, mask=red_clean)
red_outline = img.copy()
cv2.drawContours(red_outline, [largest_red], -1, (0, 255, 0), 3)
cv2.rectangle(red_outline, (x, y), last_pixel(*red_box), (255, 0, 0), 2)
```

![ภาพต้นฉบับ mask สีแดง ภาพตัดพื้นหลัง และขอบพร้อมกรอบล้อม](images/results/app1_heart_segmented.png)

ภาพขวาสุดมีกรอบสีน้ำเงินล้อมชิ้นที่ผ่านเกณฑ์ {{app1.n_red}} ชิ้น เส้นสีเขียวล้อมทั้งหัวใจด้านหน้าและส่วนของลูกกลมสีแดงที่โผล่ทางซ้าย ภาพบนพื้นดำยังมีเงาติดตามขอบล่าง พื้นที่ {{app1.red_largest_area:.1f}} px² คือพื้นที่ภายในขอบร่วมนี้ ส่วนเส้นรอบรูปยาว {{app1.red_largest_perimeter:.4f}} พิกเซล

### A1.4 ขั้นที่ 4 นับลูกโป่งแยกตามสี

กำหนดช่วง HSV แยกตามสี โดยรวมปลายช่วงและใช้ค่าสูงสุดของ $S$ และ $V$ เท่ากับ 255 ทุกกลุ่ม สีฟ้าต้องอิ่มตัวและสว่างพอที่จะแยกจากผนัง ส่วนสีม่วงยอมรับพิกเซลที่จางและมืดกว่า

| กลุ่มสี | ช่วง $H$ (รวมปลายช่วง) | $S$ ขั้นต่ำ | $V$ ขั้นต่ำ |
|---|---|---:|---:|
| แดง (red) | 0–10 หรือ 165–179 | 80 | 70 |
| เหลือง-ส้ม (yellow) | 18–29 | 60 | 100 |
| เขียวอ่อน (green) | 30–48 | 70 | 100 |
| ฟ้า (cyan) | 88–105 | 130 | 195 |
| ม่วง (purple) | 106–155 | 35 | 60 |

ตัวอย่าง HSV $(105,150,200)$ อยู่ที่ปลายช่วงสีฟ้าและผ่านเกณฑ์ทั้งสามช่อง จึงได้ 255 ใน mask สีฟ้า และได้ 0 ใน mask สีม่วงซึ่งเริ่มที่ $H=106$

ฟังก์ชัน `count_balloons_by_color` รวมช่วงของสีเดียวกัน ทำความสะอาด mask แล้วกรองขอบตามพื้นที่ด้วยเกณฑ์เดียวกับสีแดง ผลที่คืนคือ mask รายสี รายการขอบที่ผ่านเกณฑ์ และจำนวนพิกเซลก่อนทำความสะอาด นับหนึ่งชิ้นต่อขอบที่มีพื้นที่อย่างน้อย `min_area` (4,000 px²) สำหรับภาพกรอบล้อม ใช้ `cv2.getTextSize` วัดขนาดป้าย วาดพื้นป้ายด้วย `cv2.rectangle` แล้วเขียนชื่อสีและลำดับชิ้นด้วย `cv2.putText`

```python
color_ranges = {
    "red": red_ranges,
    "yellow": [((18, 60, 100), (29, 255, 255))],
    "green": [((30, 70, 100), (48, 255, 255))],
    "cyan": [((88, 130, 195), (105, 255, 255))],
    "purple": [((106, 35, 60), (155, 255, 255))],
}


def count_balloons_by_color(hsv_image, color_ranges, kernel, min_area):
    masks = {}
    contours_by_color = {}
    raw_pixels = {}
    for color, ranges in color_ranges.items():
        raw = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            selected = cv2.inRange(hsv_image, lower, upper)
            raw = cv2.bitwise_or(raw, selected)
        raw_pixels[color] = cv2.countNonZero(raw)
        masks[color] = clean_mask(raw, kernel)
        contours_by_color[color] = large_contours(external_contours(masks[color]), min_area)
    return masks, contours_by_color, raw_pixels
```

```python
masks, contours_by_color, raw_pixels = count_balloons_by_color(hsv, color_ranges, kernel, min_area)
counts = {color: len(contours) for color, contours in contours_by_color.items()}
print("Counts:", counts)
```

สำหรับตารางใน A1.5 ให้นับพิกเซลขาวใน mask หลังทำความสะอาดของแต่ละสี และวัดพื้นที่ของขอบแรกในรายการที่เรียงจากใหญ่ไปเล็ก ถ้ารายการว่างให้บันทึกพื้นที่เป็นศูนย์

```python
clean_pixels = {}
largest_area = {}
for color, contours in contours_by_color.items():
    clean_pixels[color] = cv2.countNonZero(masks[color])
    largest_area[color] = cv2.contourArea(contours[0]) if contours else 0.0
```

![ภาพพิกเซลที่เลือกในแต่ละสี และกรอบที่มีป้ายชื่อสีบนภาพต้นฉบับ](images/results/app1_all_colors_count.png)

เทียบช่อง Yellow ทางซ้ายกับกรอบใน Detected regions ทางขวา บริเวณใหญ่ทางซ้ายและแถบชิดขอบขวาผ่านเกณฑ์แยกกัน ได้ {{app1.n_yellow}} ชิ้น ส่วนสีฟ้าได้ {{app1.n_cyan}} ชิ้น แม้บริเวณหลักที่ mask เก็บได้จะเป็นเพียงเสี้ยวของลูกโป่ง

### A1.5 สรุปผลลัพธ์เทียบกับจำนวนที่นับด้วยตา

นับลูกโป่งในภาพต้นฉบับรวมลูกที่ถูกบังแต่ยังเห็นบางส่วน ให้ $T$ เป็นจำนวนที่นับด้วยตา $D$ เป็นจำนวนชิ้นที่ผ่านเกณฑ์พื้นที่ และ $E$ เป็นผลต่าง ถ้า $E$ ติดลบ แสดงว่าโปรแกรมนับขาด

$$E=D-T \tag{A1.4}$$

ตัวอย่างคำนวณจากสีแดงในภาพกรอบ หัวใจกับลูกกลมด้านหลังมีกรอบร่วมกัน จึงได้ $E=1-2=-1$ โน้ตบุ๊กบันทึกจำนวนที่นับด้วยตาใน `visual_counts` แล้วเทียบทีละสี

```python
visual_counts = {"red": 2, "yellow": 2, "green": 1, "cyan": 1, "purple": 1}
print(f"{'Color':<9} {'Raw px':>7} {'Clean px':>9} {'D':>4} {'T':>4} {'E':>4} {'Max px²':>10}")
for color in color_ranges:
    D = counts[color]
    T = visual_counts[color]
    E = D - T  # สูตร (A1.4)
    print(f"{color:<9} {raw_pixels[color]:7} {clean_pixels[color]:9} {D:4} {T:4} {E:4} "
          f"{largest_area[color]:10.1f}")
total_detected = sum(counts.values())
total_visual = sum(visual_counts.values())
total_error = total_detected - total_visual
print(f"Total: detected {total_detected}, visual {total_visual}, E = {total_error}")
```

| กลุ่มสี | โปรแกรมพบ $D$ (ชิ้น) | เทียบกับที่นับด้วยตา | พื้นที่ชิ้นใหญ่สุด (px²) |
|---|---:|---|---:|
| แดง | {{app1.n_red}} | นับขาด | {{app1.red_largest_area:.1f}} |
| เหลือง-ส้ม | {{app1.n_yellow}} | ตรงกัน | {{app1.area_yellow_largest:.1f}} |
| เขียวอ่อน | {{app1.n_lime}} | ตรงกัน | {{app1.area_lime_largest:.1f}} |
| ฟ้า | {{app1.n_cyan}} | ตรงกัน | {{app1.area_cyan_largest:.1f}} |
| ม่วง | {{app1.n_purple}} | ตรงกัน | {{app1.area_purple_largest:.1f}} |

ในตารางผลรัน คอลัมน์ `Raw px` และ `Clean px` นับพิกเซลขาวก่อนและหลังทำความสะอาด เช่น สีเขียวอ่อนมี {{app1.px_lime_clean}} พิกเซลขาวหลังทำความสะอาด ส่วนคอลัมน์ `Max px²` วัดพื้นที่ภายในขอบของชิ้นใหญ่สุด

นับด้วยตาได้ {{app1.n_visual_total}} ลูก โปรแกรมพบ {{app1.n_total}} ชิ้น ความคลาดเคลื่อนทั้งหมดมาจากกลุ่มสีแดง การเทียบรายสีจึงชี้กลับไปยังกรอบที่ต้องตรวจได้

### A1.6 ผลของการตัดแต่ละขั้น

หากต้องการดูผลของ morphology ให้นับขอบสีแดงทั้งหมดก่อนกรองพื้นที่ ทั้งใน mask ดิบและ mask ที่ทำความสะอาดแล้ว ส่วนการทดสอบความไวต่อช่วงสีฟ้าให้คง morphology และเกณฑ์พื้นที่เดิม แล้วเปลี่ยนเฉพาะขอบล่าง HSV จาก $(88,130,195)$ เป็น $(82,50,50)$ โดยคงขอบบน $(105,255,255)$

ตัวอย่าง HSV $(85,60,100)$ ต่ำกว่าขอบล่างเดิมทั้งสามช่องจึงได้ 0 แต่ผ่านช่วงที่กว้างขึ้นจึงได้ 255 เมื่อทดลองกับภาพจริง ให้นับพิกเซลขาวทั้ง mask และนับชิ้นที่ผ่านเกณฑ์พื้นที่แยกกัน

```python
loose_lower = (82, 50, 50)
cyan_lower, cyan_upper = color_ranges["cyan"][0]
sample = np.array([[[85, 60, 100]]], dtype=np.uint8)
print("Example cyan mask (main, wider):", cv2.inRange(sample, cyan_lower, cyan_upper).item(),
      cv2.inRange(sample, loose_lower, cyan_upper).item())

raw_contour_count = len(external_contours(M_raw))
loose_raw = cv2.inRange(hsv, loose_lower, cyan_upper)
loose_clean = clean_mask(loose_raw, kernel)
loose_contours = large_contours(external_contours(loose_clean), min_area)
loose_pixels = cv2.countNonZero(loose_clean)
```

![เปรียบเทียบสีแดงก่อนและหลังทำความสะอาด กับสีฟ้าช่วงหลักและช่วงกว้าง](images/results/app1_ablation.png)

ภาพสีแดงซ้ายสุดมีขอบนอก {{app1.n_red_nomorph_contours}} เส้นก่อนกรองพื้นที่ หลังทำความสะอาด เศษขาวเล็ก ๆ หายไป เหลือเฉพาะขอบของบริเวณสีแดงที่เชื่อมถึงกัน

เทียบสองภาพขวา เมื่อขยายช่วงสีฟ้า ผนังด้านซ้ายกลายเป็นบริเวณสีขาวกว้าง จำนวนพิกเซลหลังทำความสะอาดเพิ่มจาก {{app1.px_cyan_clean}} เป็น {{app1.px_cyan_loose_failure}} พิกเซล และจำนวนชิ้นที่ผ่านเกณฑ์พื้นที่เพิ่มจาก {{app1.n_cyan}} เป็น {{app1.n_cyan_loose_failure}} ชิ้น

### A1.7 กรณีที่วิธีนี้ล้มเหลว

ตรวจผิวลูกโป่งด้วยการระบายสีพิกเซลที่ mask เลือก วาดขอบเฉพาะชิ้นที่ผ่านเกณฑ์พื้นที่ แล้วอ่าน HSV ที่ตำแหน่งแสงสะท้อน ส่วนการตรวจลูกโป่งที่สัมผัสกันให้เทียบขอบร่วมกับภาพต้นฉบับ

การทดลองเรื่องแสงใช้ `cv2.convertScaleAbs` คูณค่าช่อง BGR เดิม $f$ ด้วย $\alpha=0.65$ โดยไม่มีค่าบวกเพิ่ม ในช่วงนี้ผลคูณไม่ติดลบและอยู่ในช่วง 8 บิต ค่าช่องใหม่ $g$ จึงได้จากการปัดเป็นจำนวนเต็มใกล้สุด

$$g=\operatorname{round}(\alpha f) \tag{A1.5}$$

ตัวอย่างช่องที่สว่างสุดมีค่า 255 เมื่อคูณจะได้ $0.65\times255=165.75$ ปัดเป็น 166 จากนั้นแปลงภาพใหม่เป็น HSV และใช้เกณฑ์สีชุดเดิม

```python
alpha = 0.65
f = img
g = cv2.convertScaleAbs(f, alpha=alpha)  # สูตร (A1.5)
dark_hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
print(f"Brightest channel: {alpha} x {int(f.max())} = {alpha * int(f.max()):.2f}, "
      f"dark image maximum V = {dark_hsv[:, :, 2].max()}")
dark_masks, dark_contours, _ = count_balloons_by_color(dark_hsv, color_ranges, kernel, min_area)
dark_cyan_pixels = cv2.countNonZero(dark_masks["cyan"])
dark_counts = {color: len(contours) for color, contours in dark_contours.items()}
dark_total = sum(dark_counts.values())
```

![ผิวสีฟ้าและม่วงที่ mask เลือก ขอบร่วมของสีแดง และกรอบบนภาพที่มืดลง](images/results/app1_failure_cases.png)

- **ผิวที่สีเปลี่ยนตามแสง** ภาพซ้ายแสดงสีฟ้าเป็นเสี้ยวและสีม่วงมีรูตรงกลาง ที่จุดตัวอย่างบนสีฟ้า $S$ ต่ำกว่าเกณฑ์ จุดบนสีม่วงมี $H={{app1.surface_purple_h}}$ ต่ำกว่าช่วง 106–155 ส่วนจุดบนสีเขียวอ่อนมี $H={{app1.surface_green_h}}$ สูงกว่าช่วง 30–48 และ $S={{app1.surface_green_s}}$ ต่ำกว่าเกณฑ์ 70 จึงหลุดทั้งสองเงื่อนไข สีม่วงมี {{app1.px_purple_clean}} พิกเซลขาว แม้ขอบนอกจะล้อมพื้นที่ {{app1.area_purple_largest:.1f}} px² เพราะขอบครอบรูภายในด้วย ฟ้าและม่วงยังนับตรงกับจำนวนที่เห็น
- **สีเดียวกันสัมผัสกัน** เส้นสีเขียวในภาพกลางล้อมหัวใจกับส่วนของลูกกลมด้านหลังไว้ด้วยกัน จึงนับสีแดงได้ {{app1.n_red}} ชิ้น
- **ภาพมืดลง** ภาพขวาสุดไม่มีกรอบสำหรับลูกโป่งฟ้า ค่า $V$ สูงสุดต่ำกว่าเกณฑ์สีฟ้าที่ 195 ทั้งภาพ จึงเหลือพิกเซลขาวใน mask สีฟ้า {{app1.px_dark_cyan}} พิกเซล ตรวจพบสีฟ้า {{app1.n_dark_cyan}} ชิ้น และพบรวมทุกสี {{app1.n_dark_total}} ชิ้น

### A1.8 (เสริม) ตรวจชิ้นสีฟ้าด้วยสัดส่วนพื้นที่ทับซ้อน

เมื่อขยายช่วงสีฟ้าใน A1.6 เราต้องการระบุว่าชิ้นใดครอบตำแหน่งเดิม ใช้ mask สีฟ้าหลังทำความสะอาดจากช่วงหลักเป็นภาพอ้างอิง แล้วเติมพื้นที่ภายใน contour ของช่วงกว้างทีละชิ้น ใช้ `cv2.bitwise_and` หาส่วนร่วม และใช้ `cv2.countNonZero` (บทที่ 4 หัวข้อ 4.4) นับพิกเซลส่วนร่วมนั้นเป็น $P_{\rm ov}$ ให้ $P_{\rm ref}$ เป็นจำนวนพิกเซลขาวใน mask อ้างอิง เมื่อ $P_{\rm ref}>0$ สัดส่วนอ้างอิงที่ชิ้นนั้นครอบคลุมคือ

$$r=\frac{P_{\rm ov}}{P_{\rm ref}} \tag{A1.6}$$

ตัวอย่าง ส่วนร่วม 800 พิกเซลจากอ้างอิง 1,000 พิกเซล ให้ $r=0.8$ จึงผ่านเกณฑ์ $r\ge0.5$ สำหรับภาพที่มีลูกโป่งฟ้าลูกเดียว ให้เลือกชิ้นที่ได้สัดส่วนสูงสุดในกลุ่มที่ผ่านเกณฑ์ ถ้าสัดส่วนเสมอกันให้เก็บชิ้นแรกตามลำดับพื้นที่จากใหญ่ไปเล็ก

```python
def coverage(P_ov, P_ref):
    return P_ov / P_ref  # สูตร (A1.6) เมื่อ P_ref > 0


print(f"Example coverage: 800 / 1000 = {coverage(800, 1000):.1f}")
reference = masks["cyan"]
P_ref = cv2.countNonZero(reference)
if P_ref == 0:
    raise ValueError("ต้องมีพิกเซลสีฟ้าใน mask อ้างอิงจึงจะคำนวณสัดส่วนได้")
best_ratio = 0.0
best_index = None
for i, contour in enumerate(loose_contours, start=1):
    filled = np.zeros_like(reference)
    cv2.drawContours(filled, [contour], -1, 255, -1)
    overlap = cv2.bitwise_and(filled, reference)
    P_ov = cv2.countNonZero(overlap)
    r = coverage(P_ov, P_ref)
    print(f"Region {i}: {P_ov} / {P_ref} = {r:.4f}")
    if r >= 0.5 and r > best_ratio:
        best_index = i
        best_ratio = r
matched_count = int(best_index is not None)
background_count = len(loose_contours) - matched_count
print(f"Matched region = {best_index}, matches = {matched_count}, background = {background_count}")
```

เมื่อใช้อ้างอิง {{app1.px_cyan_clean}} พิกเซล ชิ้นใหญ่สุดครอบคลุมส่วนอ้างอิงเพียงเล็กน้อย ชิ้นถัดมาครอบคลุมเกินครึ่ง ส่วนชิ้นสุดท้ายไม่มีพิกเซลร่วม จึงจับคู่กับลูกโป่งเดิมได้ {{app1.n_cyan_loose_true_balloons}} ชิ้น และจัดเป็นพื้นหลัง {{app1.n_cyan_loose_false_bg}} ชิ้น สัดส่วนนี้บอกว่าพบส่วนที่เคยเลือกไว้มากเพียงใด เพราะตัวหารคงที่ตาม mask อ้างอิง

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านไฟล์เป็นภาพสี | ตำแหน่งไฟล์ภาพ | A1.1 |
| `cv2.cvtColor` | แปลงลำดับช่องหรือปริภูมิสี | `COLOR_BGR2RGB` เพื่อแสดงภาพ และ `COLOR_BGR2HSV` เพื่อเลือกสี | A1.0, A1.1, A1.7 |
| `cv2.split` | แยกช่องภาพ | ภาพ HSV | A1.1 |
| `cv2.inRange` | เลือกพิกเซลที่ผ่านเกณฑ์ครบทุกช่อง | ขอบล่างและขอบบน HSV รวมปลายช่วง | A1.2, A1.4, A1.6 |
| `cv2.bitwise_or` | รวมพิกเซลจากหลายช่วง | mask ของช่วงที่ต้องการรวม | A1.2, A1.4 |
| `cv2.getStructuringElement` | สร้าง kernel วงรี | `MORPH_ELLIPSE`, `(7, 7)` | A1.2 |
| `cv2.morphologyEx` | ปิดช่องว่างเล็กแล้วลดจุดขาวเล็ก | ทำ `MORPH_CLOSE` ก่อน `MORPH_OPEN` ด้วย kernel เดียวกัน | A1.2, A1.4, A1.6 |
| `cv2.countNonZero` | นับพิกเซลที่มีค่าต่างจากศูนย์ | mask ช่องเดียว | A1.2, A1.4, A1.6–A1.8 |
| `cv2.findContours` | หาเส้นขอบนอก | `RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE` | A1.3, A1.4, A1.6 |
| `cv2.contourArea` | วัดพื้นที่ภายในขอบและใช้กรองชิ้น | contour แต่ละเส้น | A1.3, A1.4 |
| `cv2.arcLength` | วัดเส้นรอบรูป | `True` สำหรับเส้นปิด | A1.3 |
| `cv2.boundingRect` | หามุมซ้ายบน ความกว้าง และความสูง | contour ที่ผ่านเกณฑ์พื้นที่ | A1.3, A1.4, A1.7 |
| `cv2.bitwise_and` | ตัดพื้นหลังหรือหาส่วนร่วม | ภาพต้นฉบับกับ `mask=red_clean` หรือ mask สองภาพ | A1.3, A1.8 |
| `cv2.drawContours` | วาดขอบหรือเติมพื้นที่ภายใน | ความหนาเป็นบวกสำหรับเส้นขอบ หรือ `-1` สำหรับเติมเต็ม | A1.3, A1.7, A1.8 |
| `cv2.rectangle` | วาดกรอบหรือพื้นป้าย | มุมซ้ายบน มุมขวาล่าง สี และความหนา | A1.3, A1.4, A1.7 |
| `cv2.getTextSize`, `cv2.putText` | วัดขนาดป้ายให้พอดีกับข้อความ แล้วเขียนชื่อสี | ข้อความ แบบอักษร ขนาด และความหนา | A1.4 |
| `cv2.convertScaleAbs` | ลดความสว่างของภาพทดลอง | `alpha=0.65` | A1.7 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| ส่วนหนึ่งของสีแดงหายไป | สีแดงอยู่ทั้งสองปลายของช่วง hue | เปิดดู mask แยกแต่ละช่วง ตรวจว่ารวมด้วย OR ก่อนทำความสะอาด |
| พื้นที่ขอบนอกสีม่วงมากกว่าจำนวนพิกเซลขาว | ขอบนอกล้อมรูภายในด้วย | ใช้ `countNonZero` เมื่อต้องการจำนวนพิกเซลที่เลือก และ `contourArea` เมื่อต้องการพื้นที่ในขอบ |
| กรอบเดียวครอบลูกโป่งหลายลูก | บริเวณสีเดียวกันเชื่อมติดกันใน mask | วางขอบทับภาพต้นฉบับเพื่อตรวจว่าขอบนั้นล้อมลูกใดบ้างก่อนแปลผลจำนวน |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้ได้โดยลำพังจากโฟลเดอร์โน้ตบุ๊ก `balloon_pipeline` รับตำแหน่งไฟล์ภาพกับเกณฑ์พื้นที่ และคืนภาพตัดพื้นหลังสีแดง ภาพพร้อมกรอบ และรายการวัดแยกตามสี แต่ละรายการเก็บพื้นที่ เส้นรอบรูป และกรอบ $(x,y,w,h)$ ตามลำดับ

```python
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_DIR = "../../images"

def balloon_pipeline(image_path, min_area=4000):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"อ่านไฟล์ภาพไม่ได้ที่ {image_path}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ranges = {"red": [(0, 10, 80, 70), (165, 179, 80, 70)], "yellow": [(18, 29, 60, 100)],
              "green": [(30, 48, 70, 100)], "cyan": [(88, 105, 130, 195)],
              "purple": [(106, 155, 35, 60)]}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    annotated = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    measurements = {}
    for color, intervals in ranges.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for h_low, h_high, s_low, v_low in intervals:
            part = cv2.inRange(hsv, (h_low, s_low, v_low), (h_high, 255, 255))
            mask = cv2.bitwise_or(mask, part)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if color == "red":
            red_cutout = cv2.bitwise_and(img, img, mask=mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        measurements[color] = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(contour)
                measurements[color].append((area, cv2.arcLength(contour, True), (x, y, w, h)))
                cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), (0, 0, 0), 2)
                (label_w, label_h), baseline = cv2.getTextSize(color, font, 0.55, 1)
                left = max(0, min(x, img.shape[1] - label_w - 5))
                top = max(0, min(y, img.shape[0] - label_h - baseline - 3))
                end = (left + label_w + 4, top + label_h + baseline + 2)
                cv2.rectangle(annotated, (left, top), end, (0, 0, 0), -1)
                cv2.putText(annotated, color, (left + 2, top + label_h + 1), font,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return red_cutout, annotated, measurements

cutout, boxed, measured = balloon_pipeline(os.path.join(IMAGE_DIR, "balloon.jpg"))
print({color: len(items) for color, items in measured.items()})
plt.figure(figsize=(10, 4))
plt.imshow(cv2.cvtColor(np.hstack([cutout, boxed]), cv2.COLOR_BGR2RGB))
plt.title("Red cutout and detected regions")
plt.axis("off")
plt.show()
```

เมื่อรันกับ `balloon.jpg` ได้สีแดง {{app1.n_red}} ชิ้น เหลือง-ส้ม {{app1.n_yellow}} ชิ้น เขียวอ่อน {{app1.n_lime}} ชิ้น ฟ้า {{app1.n_cyan}} ชิ้น และม่วง {{app1.n_purple}} ชิ้น ภาพที่แสดงวางส่วนสีแดงบนพื้นดำไว้ทางซ้าย และภาพกรอบพร้อมชื่อสีไว้ทางขวา

### โจทย์ท้ายบท

1. ทดลองแยกลูกโป่งแดงสองลูกด้วยวิธีในบทที่ 15 ใช้ `cv2.distanceTransform` วัดระยะจากพิกเซลใน mask ถึงพื้นหลัง ใช้จุดภายในลูกโป่งแต่ละลูกเป็นจุดตั้งต้นให้ `cv2.watershed` แบ่งพื้นที่ แล้ววาดขอบเทียบกับภาพต้นฉบับ
2. ย้ายส่วนสีแดงไปวางบนภาพ `Taj_Mahal.jpg` ตามวิธีวางโลโก้ในบทที่ 8 ใช้ `cv2.resize` ปรับขนาดภาพและ mask ให้พอดีกับบริเวณที่จะวาง ใช้ `cv2.bitwise_not` กลับค่า mask เพื่อเก็บส่วนพื้นหลัง แล้วรวมกับส่วนลูกโป่ง เปรียบเทียบขอบที่ได้กับการใช้ `cv2.GaussianBlur` (บทที่ 10) ทำให้ขอบ mask นุ่มก่อนผสมภาพตามน้ำหนัก

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์สุดท้ายรวบรวมขนาดภาพ จำนวนพิกเซล ค่าที่วัดจากขอบ และผลนับจากภาพต้นฉบับ การขยายช่วงสีฟ้า และการลดความสว่าง แล้วเขียนเป็น JSON ซึ่งเก็บชื่อค่าคู่กับตัวเลขไว้ในไฟล์ `../results/app1.json` เมื่อรันจากโฟลเดอร์โน้ตบุ๊ก

> **ลองรัน:** เปิด `notebooks/app1_balloons.ipynb` แล้วรันตั้งแต่ A1.0 ถึง A1.8 ตามลำดับ จากนั้นรันตัวอย่างเต็มเพื่อตรวจผลรายสี

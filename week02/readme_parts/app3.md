## แอปพลิเคชัน 3 — ดึงข้อความ “ฝนทั่งให้เป็นเข็ม” ออกจากภาพถ่าย

> **โจทย์:** ตัดบรรทัดสีขาว “ฝนทั่งให้เป็นเข็ม” ออกจากภาพถ่าย `thai_text1.jpg` ให้ได้ตัวอักษรสีดำบนพื้นขาว โดยยังอ่านสระ วรรณยุกต์ และเครื่องหมายคำพูดได้ครบ

Notebook: [notebooks/app3_thai_text.ipynb](notebooks/app3_thai_text.ipynb) · สไลด์: {{deck.app3_link}}

**แผนที่ของบท**

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A3.0 เตรียมเครื่องมือ | `## A3.0 เตรียมเครื่องมือ` | ภาพถ่ายพร้อมแกนพิกัดสำหรับอ่านตำแหน่งบรรทัด | `cv2.imread`, `cv2.cvtColor` |
| ภาพรวมของ pipeline | `## ภาพรวมของ pipeline` | ลำดับงานตั้งแต่เลือกพิกเซลจนถึงตัดบรรทัด | — |
| A3.1 เลือกพิกเซลสว่าง | `## A3.1 ขั้นที่ 1 เลือกพิกเซลสว่างด้วย threshold` | กราฟความสว่างและภาพเปรียบเทียบพิกเซลที่เกณฑ์แต่ละค่าเลือก | `cv2.calcHist`, `cv2.threshold`, `cv2.countNonZero` |
| A3.2 กรองชิ้นส่วน | `## A3.2 ขั้นที่ 2 กรองชิ้นส่วนด้วย connected components` | ชิ้นส่วนที่ติดกันแยกตามสี และข้อความหลังตัดแถบขอบขวา | `cv2.connectedComponentsWithStats` |
| A3.3 หากรอบบรรทัด | `## A3.3 ขั้นที่ 3 เชื่อมชิ้นส่วนแล้วหากรอบบรรทัด` | ชิ้นส่วนที่เชื่อมกันและกรอบบนภาพถ่าย | `cv2.morphologyEx`, `cv2.findContours`, `cv2.boundingRect` |
| A3.4 ตัดข้อความ | `## A3.4 ขั้นที่ 4 ตัดข้อความและกลับสี` | ภาพตัดจากต้นฉบับ สีเดิมบนพื้นดำ และตัวดำบนพื้นขาว | `cv2.bitwise_and`, `cv2.bitwise_not` |
| A3.5 สรุปผลลัพธ์ | `## A3.5 สรุปผลลัพธ์` | ตัวเลขแต่ละขั้นเทียบกับตำแหน่งและรูปร่างตัวอักษร | — |
| A3.6 ตัดทีละขั้น | `## A3.6 ผลของการตัดแต่ละขั้น` | จำนวนเส้นขอบ กรอบที่เลือก และเส้นตัวอักษรที่เหลือเมื่อเปลี่ยนวิธีกรอง | `cv2.findContours`, `cv2.morphologyEx` |
| A3.7 ทดสอบความสว่าง | `## A3.7 กรณีที่วิธีนี้ล้มเหลว` | ตำแหน่งที่ข้อความหายและตำแหน่งที่กรอบไปครอบพื้นหลัง | `cv2.convertScaleAbs`, `cv2.contourArea` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | วิธีตรวจเมื่อพิกเซลหรือกรอบอยู่ผิดตำแหน่ง | — |
| ตัวอย่างเต็ม | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | กรอบและภาพข้อความจากการเรียกฟังก์ชันครั้งเดียว | `extract_text` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | ภาพฝึกสองภาพและโจทย์แยกข้อความสีเข้ม | `cv2.threshold`, `cv2.medianBlur` |
| บันทึกผลสำหรับผู้สอน | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์รวมค่าที่วัดได้ | `json.dump` |

### A3.0 เตรียมเครื่องมือ

เปิดภาพต้นฉบับเพื่อหาตำแหน่งของบรรทัดสีขาว จุดกำเนิดของภาพอยู่ที่มุมซ้ายบน คอลัมน์ $x$ เพิ่มไปทางขวาและแถว $y$ เพิ่มลงด้านล่าง อ่านภาพต้นฉบับจาก `IMAGE_DIR` เก็บภาพผลใน `OUTPUT_DIR` และบันทึกค่าที่วัดได้ใน `RESULT_FILE` โดยอ้างพาธจากโฟลเดอร์โน้ตบุ๊ก

OpenCV ใช้ `imread` อ่านช่องสีตามลำดับน้ำเงิน เขียว แดง (BGR) ส่วน Matplotlib แสดงสีตามลำดับแดง เขียว น้ำเงิน (RGB) จึงใช้ `cvtColor` สลับช่องก่อนแสดงภาพ (บทที่ 2) ฟังก์ชัน `show` ใช้แสดงภาพเทียบกันและบันทึกภาพเมื่อระบุชื่อไฟล์

```python
import os
import json

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_DIR = "../../images"
```

อ่านภาพจากโฟลเดอร์ที่กำหนด แล้วแสดงภาพพร้อมแกนพิกัดเพื่อระบุตำแหน่งข้อความ

```python
image_path = os.path.join(IMAGE_DIR, "thai_text1.jpg")
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"อ่านภาพไม่ได้ที่ {image_path}")
image_height, image_width = image.shape[:2]
print(f"ขนาด (กว้าง × สูง) = {image_width} × {image_height} px")
fig, axis = plt.subplots(figsize=(7, 5))
axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axis.set(xlabel="x (px)", ylabel="y (px)", title="Source image")
fig.tight_layout()
plt.show()
plt.close(fig)
```

ภาพกว้าง {{app3.image_width}} พิกเซล สูง {{app3.image_height}} พิกเซล บนแกนพิกัดจะเห็นบรรทัดสีขาวอยู่เหนือบรรทัดสีเข้มและมีแถบขาวชิดขอบขวา ใช้บรรทัดสีขาวเป็นตำแหน่งอ้างอิง เมื่อตัดภาพใน Python ให้ระบุแถวก่อนคอลัมน์

### ภาพรวมของ pipeline

Pipeline คือลำดับการประมวลผลที่ส่งผลจากขั้นหนึ่งให้ขั้นถัดไป สำหรับภาพนี้แต่ละขั้นทำหน้าที่ดังนี้

1. เปรียบเทียบ histogram หรือจำนวนพิกเซลในแต่ละระดับความสว่าง แล้วใช้ threshold หรือค่าเกณฑ์ สร้าง mask ซึ่งแสดงพิกเซลที่เลือกเป็นสีขาว นับพิกเซลที่ได้จากแต่ละเกณฑ์ (บทที่ 2, 4, 5 และ 9)
2. แยก connected components หรือกลุ่มพิกเซลขาวที่ติดกัน เก็บชิ้นส่วนที่มีพื้นที่อย่างน้อย 20 พิกเซล สูงน้อยกว่า 150 พิกเซล และอยู่พ้นสองคอลัมน์ขวาสุด (บทที่ 13)
3. ทำ closing โดยขยายแล้วหดบริเวณสีขาวเพื่อเชื่อมชิ้นส่วน หา contour หรือเส้นขอบนอกของก้อนที่เชื่อมแล้ว เลือกเส้นที่ล้อมพื้นที่มากที่สุด แล้ววาดกรอบและป้ายบนภาพถ่าย (บทที่ 7, 12 และ 13)
4. ใช้กรอบนั้นตัดภาพโดยเผื่อขอบ แล้วกลับสี mask จากขั้นที่ 2 เพื่อเก็บรูปร่างตัวอักษรเดิมบนพื้นขาว (บทที่ 3 และ 8)

### A3.1 ขั้นที่ 1 เลือกพิกเซลสว่างด้วย threshold

ใช้แถบที่ครอบข้อความเป็นบริเวณที่สนใจ (region of interest หรือ ROI) เพื่อศึกษาเกณฑ์ จากนั้นใช้เกณฑ์กับภาพเต็มเพื่อค้นหาบรรทัด แปลงภาพเป็น grayscale หรือภาพความสว่างช่องเดียว ตัด ROI ที่แถว `460:530` และคอลัมน์ `140:540` โดยไม่นับตำแหน่งปลาย

ใช้ `calcHist` นับพิกเซลในช่องสีที่ 0 แบ่งความสว่างช่วง $[0,256)$ เป็น 256 ช่อง เมื่อวาดกราฟให้หารจำนวนในแต่ละช่องด้วยค่าสูงสุดของกราฟนั้นเพื่อเทียบรูปทรง เปอร์เซ็นไทล์ที่ 95 คือระดับความสว่างที่ครอบคลุมค่าประมาณ 95% ของ ROI เมื่อเรียงจากน้อยไปมาก

วิธี Otsu เลือกเกณฑ์ $T$ จาก histogram ทั้งภาพให้ความแปรปรวนระหว่างสองกลุ่มสูงสุด ส่วนเกณฑ์คงที่ใช้ $T=235$ เพื่อทดสอบการเลือกตัวอักษรสีเกือบขาว ทั้งสองวิธีใช้ `threshold` แปลงความสว่าง $g$ เป็นค่า $M(g)$ ใน mask แล้วใช้ `countNonZero` (บทที่ 4 หัวข้อ 4.4) นับพิกเซลขาว

$$M(g)=\begin{cases}255 & g>T\\0 & g\le T\end{cases} \tag{A3.1}$$

ตัวอย่างที่รอยต่อของเกณฑ์ เมื่อ $T=235$ จะได้ $M(235)=0$ และ $M(236)=255$

```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
text_rows = slice(460, 530)
text_cols = slice(140, 540)
text_roi = gray[text_rows, text_cols]
hist_full = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
hist_roi = cv2.calcHist([text_roi], [0], None, [256], [0, 256]).ravel()
text_roi_p95 = float(np.percentile(text_roi, 95))

T = 235
gray_pair = np.array([[235, 236]], dtype=np.uint8)
_, pair_mask = cv2.threshold(gray_pair, T, 255, cv2.THRESH_BINARY)
print("ตัวอย่าง g =", gray_pair[0].tolist(), "ได้ M =", pair_mask[0].tolist())
otsu_threshold, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
_, fixed_mask = cv2.threshold(gray, T, 255, cv2.THRESH_BINARY)  # สูตร (A3.1): M(g)
otsu_white = cv2.countNonZero(otsu_mask)
fixed_white = cv2.countNonZero(fixed_mask)
```

![แถบข้อความ กราฟความสว่าง และ mask ของ Otsu กับเกณฑ์คงที่](images/results/app3_threshold_compare.png)

แถวบนขยายแถบข้อความและแสดงคำอธิบายเส้น แถวล่างซ้ายเป็นกราฟความถี่เทียบกับยอดของแต่ละชุดข้อมูล กราฟสีส้มของ ROI มียอดสูงสุดทางซ้ายของเกณฑ์ Otsu และมียอดเล็กกว่าที่ปลายสว่าง เปอร์เซ็นไทล์ที่ 95 อยู่ที่ {{app3.text_roi_p95:.1f}} แผง Otsu ล่างกลางที่ $T={{app3.otsu_threshold}}$ เลือกทั้งตัวอักษรและส่วนสว่างของถุงมือกับหัวค้อน รวมทั้งภาพ {{app3.otsu_white_px:,d}} พิกเซล ส่วนแผงล่างขวาที่ $T={{app3.fixed_threshold}}$ เหลือ {{app3.fixed_white_px:,d}} พิกเซล เห็นเส้นตัวอักษรชัดขึ้น แต่ยังมีแถบขาวชิดขอบขวา จึงใช้ mask จากเกณฑ์คงที่เป็นจุดเริ่มต้นของการกรอง

### A3.2 ขั้นที่ 2 กรองชิ้นส่วนด้วย connected components

สระและวรรณยุกต์อาจแยกจากพยัญชนะ จึงพิจารณาพื้นที่และตำแหน่งของแต่ละชิ้นก่อนเชื่อมบรรทัด `connectedComponentsWithStats` กำหนดหมายเลขกลุ่ม (label) โดยนับเพื่อนบ้านแปดทิศรวมแนวทแยง หมายเลข 0 คือพื้นหลัง จึงเริ่มตรวจชิ้นส่วนที่หมายเลข 1

แต่ละแถวของ `stats` เก็บ $(x,y,w,h,A)$ ตามลำดับ คือคอลัมน์ซ้าย แถวบน ความกว้าง ความสูง และจำนวนพิกเซลของชิ้น ให้ $W$ เป็นความกว้างภาพ ชิ้นส่วนสิ้นสุดที่คอลัมน์ $x+w-1$ จึงใช้เงื่อนไขสุดท้ายของสูตรเพื่อเว้นสองคอลัมน์ขวาสุด

$$\mathrm{keep}=(A\ge20)\land(h<150)\land(x+w<W-1) \tag{A3.2}$$

ตัวอย่าง เมื่อ $W=702$ ชิ้นที่ $x=100,w=5,h=4,A=20$ ผ่านเกณฑ์ เพราะ $20\ge20$, $4<150$ และ $100+5=105<701$ ฟังก์ชัน `filter_components` เริ่มจาก mask สีดำแล้วเติมสีขาวเฉพาะพิกเซลของชิ้นที่ผ่านเกณฑ์

```python
def keep_component(x, w, h, A, W):
    return A >= 20 and h < 150 and x + w < W - 1  # สูตร (A3.2)


def filter_components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    areas = []
    for i in range(1, count):
        x, y, w, h, A = stats[i]
        if keep_component(x, w, h, A, mask.shape[1]):
            clean[labels == i] = 255
            areas.append(int(A))
    return clean, labels, stats, areas


print(f"x + w = {100 + 5}, W - 1 = {image_width - 1}")
print("ชิ้นตัวอย่างผ่านเกณฑ์ =", keep_component(100, 5, 4, 20, image_width))
clean_mask, labels, stats, kept_areas = filter_components(fixed_mask)
raw_count = len(stats) - 1
kept_count = len(kept_areas)
clean_white = cv2.countNonZero(clean_mask)
```

![ชิ้นส่วนก่อนกรอง สีประจำกลุ่ม และ mask หลังกรอง](images/results/app3_components_clean.png)

คอลัมน์ซ้ายแสดงแถบข้อความ กลางขยายมุมซ้ายบน และขวาขยายริมขวา แถวบนเป็น mask ก่อนกรอง แถวกลางแยกสีตาม label แถวล่างหลังกรองไม่มีจุดที่มุมและแถบสีขาวที่ริมภาพ ส่วนเครื่องหมายเหนือบรรทัดยังแยกจากพยัญชนะ จาก {{app3.raw_components}} ชิ้น เก็บไว้ {{app3.kept_glyph_components}} ชิ้น ชิ้นที่เก็บมีพื้นที่ตั้งแต่ {{app3.min_glyph_area}} ถึง {{app3.max_glyph_area}} พิกเซล รวม {{app3.clean_text_px:,d}} พิกเซล จำนวนชิ้นนี้จึงใช้แทนจำนวนตัวอักษรโดยตรงไม่ได้

### A3.3 ขั้นที่ 3 เชื่อมชิ้นส่วนแล้วหากรอบบรรทัด

ต้องการกรอบเดียวที่ครอบพยัญชนะและเครื่องหมาย ใช้ kernel หรือแบบรูปที่กำหนดบริเวณเพื่อนบ้าน การขยาย (dilation) ให้ผลเป็นขาวเมื่อมีจุดขาวในบริเวณนั้น ส่วนการหด (erosion) ให้ผลเป็นขาวเมื่อขาวทั้งบริเวณ `getStructuringElement` สร้าง kernel สี่เหลี่ยมกว้าง 25 สูง 11 พิกเซล แล้ว `morphologyEx` ทำ closing เพื่อเชื่อมช่องว่างระหว่างอักษรตามแนวนอนและเชื่อมเครื่องหมายตามแนวตั้ง

บน mask ที่เชื่อมแล้ว `findContours` หาเฉพาะขอบนอก (`RETR_EXTERNAL`) และเก็บจุดปลายของช่วงตรง (`CHAIN_APPROX_SIMPLE`) เรียงเส้นตามพื้นที่ที่ `contourArea` วัดได้จากมากไปน้อย แล้วใช้ `boundingRect` หากรอบขนานแกนของเส้นอันดับแรก สำหรับกรอบ $(x,y,w,h)$ มุมขวาล่างที่ส่งให้ `rectangle` เป็นพิกเซลสุดท้ายที่ต้องการวาด

$$(x_{\rm last},y_{\rm last})=(x+w-1,y+h-1) \tag{A3.3}$$

เช่น กรอบ $(10,20,3,2)$ มีมุมสุดท้ายที่ $(10+3-1,20+2-1)=(12,21)$ โค้ดวาดกรอบบนสำเนาภาพต้นฉบับ แล้วเขียนป้ายเหนือกรอบด้วย `putText`

```python
def last_corner(x, y, w, h):
    return x + w - 1, y + h - 1  # สูตร (A3.3)


def external_contours(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(contours, key=cv2.contourArea, reverse=True)


def group_line(mask, kernel):
    grouped = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return grouped, external_contours(grouped)


print("มุมสุดท้ายของกรอบตัวอย่าง =", last_corner(10, 20, 3, 2))
line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 11))
line_mask, line_contours = group_line(clean_mask, line_kernel)
if not line_contours:
    raise ValueError("ไม่พบ contour ของบรรทัดข้อความในภาพต้นฉบับ")
line_box = cv2.boundingRect(line_contours[0])
line_x, line_y, line_width, line_height = line_box
overlay = image.copy()
cv2.rectangle(overlay, (line_x, line_y), last_corner(*line_box), (0, 255, 0), 2)
cv2.putText(overlay, "Text line", (line_x, line_y - 10), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, (0, 255, 0), 2, cv2.LINE_AA)
```

![เส้นตัวอักษรก่อนเชื่อม ก้อนหลัง closing และกรอบบรรทัดบนภาพถ่าย](images/results/app3_line_grouping.png)

ทั้งสามแผงขยายบริเวณบรรทัดเดียวกัน แผงกลางเห็นเส้นตัวอักษรเชื่อมเป็นก้อน ได้ contour ภายนอก {{app3.line_block_count}} เส้น กรอบสีเขียวในแผงขวาอยู่ที่ $({{app3.line_bbox_x}},{{app3.line_bbox_y}},{{app3.line_bbox_w}},{{app3.line_bbox_h}})$ ครอบตั้งแต่เครื่องหมายคำพูดเปิดถึงเครื่องหมายคำพูดปิด ขั้นถัดไปใช้กรอบนี้กับ mask ในแผงซ้ายที่ยังเห็นเส้นตัวอักษรแยกกัน

### A3.4 ขั้นที่ 4 ตัดข้อความและกลับสี

เผื่อขอบรอบกรอบบรรทัดด้านละ $p=8$ พิกเซล ให้ $W,H$ เป็นความกว้างและความสูงของภาพ ขอบเริ่มต้น $(x_0,y_0)$ ต้องไม่ต่ำกว่าศูนย์ ส่วนขอบหยุด $(x_1,y_1)$ ไปได้ถึงขนาดภาพเพราะ Python ไม่นับตำแหน่งปลาย

$$x_0=\max(0,x-p),\quad x_1=\min(W,x+w+p),\quad y_0=\max(0,y-p),\quad y_1=\min(H,y+h+p) \tag{A3.4}$$

ตัวอย่างคำนวณจากกรอบใน A3.3 ระยะเผื่อทั้งสองด้านอยู่ภายในภาพ จึงได้ความกว้าง $w+2p={{app3.line_bbox_w}}+2\times8={{app3.crop_width}}$ และความสูง $h+2p={{app3.line_bbox_h}}+2\times8={{app3.crop_height}}$ พิกเซล

ตัดภาพถ่ายและ mask ก่อน closing ด้วยช่วงเดียวกัน `[y0:y1, x0:x1]` ฟังก์ชัน `bitwise_and` คงสีเดิมของภาพถ่ายไว้เฉพาะจุดที่ mask เลือก ส่วน `bitwise_not` กลับค่า mask แบบ 8 บิตตาม $255-M$ ตัวอักษรที่มีค่า 255 จึงได้ 0 และพื้นหลังที่มีค่า 0 ได้ 255

```python
def padded_bounds(box, W, H, p):
    x, y, w, h = box
    x0 = max(0, x - p)  # สูตร (A3.4): ขอบเริ่มต้น
    y0 = max(0, y - p)
    x1 = min(W, x + w + p)  # สูตร (A3.4): ขอบหยุด
    y1 = min(H, y + h + p)
    return x0, y0, x1, y1


x0, y0, x1, y1 = padded_bounds(line_box, image_width, image_height, p=8)
crop_original = image[y0:y1, x0:x1]
crop_mask = clean_mask[y0:y1, x0:x1]
crop_on_black = cv2.bitwise_and(crop_original, crop_original, mask=crop_mask)
crop_on_white = cv2.bitwise_not(crop_mask)  # 255 - M
crop_height, crop_width = crop_on_white.shape
```

![ภาพตัดจากภาพถ่าย สีเดิมบนพื้นดำ และตัวอักษรดำบนพื้นขาว](images/results/app3_extracted_text.png)

เทียบแผงล่างกับแผงบน ภาพตัดขนาด {{app3.crop_width}} × {{app3.crop_height}} พิกเซลอ่านได้ว่า “ฝนทั่งให้เป็นเข็ม” เห็นทั้งเครื่องหมายคำพูดสองข้างและไม้ไต่คู้ในคำว่า “เป็น” และ “เข็ม” เพราะใช้เส้นตัวอักษรจาก mask ก่อนเชื่อม

### A3.5 สรุปผลลัพธ์

ตรวจทั้งจำนวนพิกเซลที่เลือกและตำแหน่งของพิกเซลเหล่านั้น โดยเทียบกรอบและภาพตัดกับบรรทัดสีขาวในภาพถ่าย

| สิ่งที่ตรวจ | ผลที่วัดได้ | สิ่งที่ตรวจด้วยตา |
|---|---:|---|
| พิกเซลขาวจาก Otsu ที่ $T={{app3.otsu_threshold}}$ | {{app3.otsu_white_px:,d}} พิกเซล | พื้นหลังส่วนบนเป็นปื้นขาวกว้าง |
| พิกเซลขาวที่ $T={{app3.fixed_threshold}}$ | {{app3.fixed_white_px:,d}} พิกเซล | เห็นข้อความและแถบขาวขอบขวา |
| ชิ้นส่วนก่อนกรอง → หลังกรอง | {{app3.raw_components}} → {{app3.kept_glyph_components}} ชิ้น | เครื่องหมายเหนือบรรทัดยังอยู่ |
| พื้นที่หลังกรอง | {{app3.clean_text_px:,d}} พิกเซล | แถบขอบขวาหายไป |
| จำนวนกรอบบรรทัด | {{app3.line_block_count}} กรอบ | ตรงกับบรรทัดสีขาวที่ต้องการ |
| กรอบ $(x,y,w,h)$ | $({{app3.line_bbox_x}},{{app3.line_bbox_y}},{{app3.line_bbox_w}},{{app3.line_bbox_h}})$ | ครอบเครื่องหมายคำพูดทั้งสองข้าง |
| ภาพตัดสุดท้าย | {{app3.crop_width}} × {{app3.crop_height}} พิกเซล | อ่านข้อความสีดำได้ครบทั้งบรรทัด |

### A3.6 ผลของการตัดแต่ละขั้น

ใช้ภาพเดิมแล้วข้ามทีละขั้น เมื่อส่ง grayscale ให้ `filter_components` โดยตรง ฟังก์ชันหา connected components ถือว่าพิกเซลทุกค่าที่ต่างจากศูนย์เป็นส่วนหน้า เมื่อข้ามการกรองให้ทำ closing กับ mask ดิบ ส่วนเมื่อข้าม closing ให้หา contour จาก mask ที่กรองแล้ว

```python
clean_without_threshold, _, _, _ = filter_components(gray)
_, contours_without_threshold = group_line(clean_without_threshold, line_kernel)
_, contours_without_filter = group_line(fixed_mask, line_kernel)
contours_without_closing = external_contours(clean_mask)
```

| การทดลอง | จำนวน contour ภายนอก | กรอบที่เลือก |
|---|---:|---|
| ครบทุกขั้น | {{app3.line_block_count}} | ครอบทั้งบรรทัด |
| ข้าม threshold | {{app3.skip_threshold_blocks}} | ไม่มีกรอบให้เลือก |
| ข้ามการกรอง | {{app3.skip_component_filter_blocks}} | ยังได้กรอบเดิมแม้มีเส้นขอบให้เลือกมากขึ้น |
| ข้าม closing | {{app3.skip_closing_blocks}} | ครอบเพียงส่วนหนึ่งของบรรทัด |

หากหยุดก่อนขั้นตัดและกลับสี ผลที่ได้ยังเป็นภาพถ่ายทั้งภาพพร้อมกรอบสีเขียว ภาพใน A3.3 ขยายเฉพาะบริเวณกรอบนี้

อีกวิธีที่ทดลองในขั้นกรองคือ opening ซึ่งทำ erosion แล้วตามด้วย dilation ด้วย kernel สี่เหลี่ยม $5\times5$ บน mask ดิบ นับเฉพาะชิ้นที่มีพื้นที่อย่างน้อย 10 พิกเซลเมื่อนับจำนวนชิ้น แต่ให้นับจุดขาวทุกจุดเมื่อวัดพื้นที่ วัดแถบขวาจากชิ้นที่แตะคอลัมน์สุดท้ายจริง ๆ ซึ่งมี $x+w=W$ ทั้งก่อนและหลัง opening

```python
open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
opened_mask = cv2.morphologyEx(fixed_mask, cv2.MORPH_OPEN, open_kernel)
_, _, opened_stats, _ = cv2.connectedComponentsWithStats(opened_mask)
open_count = 0
for x, y, w, h, area in opened_stats[1:]:
    if area >= 10:
        open_count += 1
```

![ผลของ opening ต่อเส้นตัวอักษรและแถบขอบขวา เทียบกับการกรองชิ้นส่วน](images/results/app3_ablation.png)

ภาพแรก ที่สอง และขวาสุดตัดแถบข้อความเดียวกัน แผง opening เหลือเพียงเศษเส้นในตำแหน่งข้อความ มี {{app3.failure_open5_comps}} ชิ้นที่ถึงเกณฑ์นับชิ้น และมีจุดขาวทั้งภาพ {{app3.failure_open5_px:,d}} พิกเซล ใน ROI ลดจาก {{app3.fail_base_roi_px:,d}} เหลือ {{app3.failure_open5_roi_px:,d}} พิกเซล ส่วนแผงขยายที่ล้อมด้วยสีเทายังเห็นแถบขาวติดขอบขวา

ชิ้นที่แตะขอบขวากว้าง {{app3.right_border_width_px}} พิกเซลตลอดความสูงภาพ ทั้งก่อนและหลัง opening จึงนับจุดขาวได้ {{app3.right_border_width_px}} × {{app3.image_height}} = {{app3.failure_open5_border_px:,d}} พิกเซลเท่ากัน ค่าเริ่มต้นของพิกเซลนอกภาพ (`borderValue`) สำหรับ erosion ไม่ลดค่าต่ำสุดในหน้าต่าง ทำให้จุดขาวชิดขอบบางส่วนผ่านการหด แล้วขยายกลับเต็มความกว้างเดิม แผงขวาสุดแสดงผลของการกรองชิ้นส่วนตามพื้นที่ ความสูง และตำแหน่ง ซึ่งยังเก็บเส้นตัวอักษรไว้ ดูผลที่ริมภาพในคอลัมน์ขวาของ A3.2

### A3.7 กรณีที่วิธีนี้ล้มเหลว

ทดสอบว่าเกณฑ์เดิมยังเลือกข้อความได้หรือไม่เมื่อเปลี่ยนเฉพาะความสว่าง ให้ $g$ เป็นค่าความสว่างเดิมและ $\alpha$ เป็นตัวคูณบวก ฟังก์ชัน `convertScaleAbs` ที่ค่าชดเชยเป็นศูนย์คูณความสว่าง ปัดเป็นจำนวนเต็มที่ใกล้ที่สุด และจำกัดผล $g'$ ให้อยู่ในช่วงของภาพ 8 บิต

$$g'=\min(255,\mathrm{round}(\alpha g)) \tag{A3.5}$$

ตัวอย่าง เมื่อ $g=200$ และ $\alpha=0.95$ จะได้ $g'=190$ ใช้เกณฑ์ $T={{app3.fixed_threshold}}$ และ kernel เดิมทุกครั้ง แล้วนับพิกเซลที่ผ่านเกณฑ์ใน ROI และตรวจ contour หลังกรองและเชื่อมชิ้นส่วน

```python
def analyze_brightness(gray, alpha, threshold, kernel):
    scaled = cv2.convertScaleAbs(gray, alpha=alpha, beta=0)  # สูตร (A3.5)
    _, mask = cv2.threshold(scaled, threshold, 255, cv2.THRESH_BINARY)
    clean, _, raw_stats, areas = filter_components(mask)
    _, contours = group_line(clean, kernel)
    return mask, clean, raw_stats, areas, contours
```

| ตัวคูณความสว่าง | พิกเซลขาวใน ROI | ผลการหา contour |
|---:|---:|---|
| 1.00 | {{app3.fail_base_roi_px:,d}} | พบกรอบบรรทัด |
| 0.95 | {{app3.fail_dark05_text_px:,d}} | ยังพบ contour ให้เลือก |
| 0.90 | {{app3.fail_dark10_text_px:,d}} | ไม่มี contour ให้เลือก |

เมื่อเพิ่มความสว่าง ให้เทียบพื้นที่ภายใน contour ที่ใหญ่ที่สุดกับพื้นที่ของ contour อันดับถัดไป แล้วตรวจตำแหน่งของกรอบทั้งคู่ในภาพ

```python
_, bright_clean, bright_stats, bright_areas, bright_contours = analyze_brightness(
    gray, 1.25, T, line_kernel
)
bright_box = cv2.boundingRect(bright_contours[0])
bright_false_area = cv2.contourArea(bright_contours[0])
bright_text_area = cv2.contourArea(bright_contours[1])
bright_white = cv2.countNonZero(bright_clean)
```

![แถบข้อความเมื่อภาพมืดลง และกรอบสองอันดับแรกเมื่อภาพสว่างขึ้น](images/results/app3_failure_cases.png)

แผงซ้ายที่ $\alpha=0.90$ เห็นพื้นดำตลอด ROI ในกรอบเหลือง ส่วนแผงขวาที่ $\alpha=1.25$ มี {{app3.fail_bright25_kept_comps}} ชิ้นผ่านการกรอง รวม {{app3.fail_bright25_clean_px:,d}} พิกเซล หลัง closing พบ {{app3.fail_bright25_blocks}} contour กรอบแดงอันดับแรก $({{app3.fail_bright25_bbox_x}},{{app3.fail_bright25_bbox_y}},{{app3.fail_bright25_bbox_w}},{{app3.fail_bright25_bbox_h}})$ อยู่บนพื้นหลังที่ขอบซ้าย ชิ้นดิบตรงนั้นผ่านเกณฑ์ความสูงและอยู่ห่างจากขอบขวา พื้นที่ภายใน contour ของพื้นหลังวัดได้ {{app3.fail_bright25_false_area:,.1f}} px² มากกว่าของข้อความในกรอบเขียวที่วัดได้ {{app3.fail_bright25_text_area:,.1f}} px² จึงเลือกกรอบผิด

ที่ $\alpha=1.30$ ชิ้นดิบขนาดใหญ่ที่แตะขอบซ้ายสูง {{app3.fail_bright30_left_comp_h}} พิกเซล จึงถูกตัดด้วยเกณฑ์ $h<150$ กรอบที่เลือกกลับมาอยู่ที่ $({{app3.fail_bright30_bbox_x}},{{app3.fail_bright30_bbox_y}},{{app3.fail_bright30_bbox_w}},{{app3.fail_bright30_bbox_h}})$ ตรงกับบรรทัดเดิม เมื่อใช้เกณฑ์ความสว่างคงที่จึงต้องตรวจตำแหน่งของกรอบด้วย

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านภาพสีจากไฟล์ | เส้นทางของไฟล์ภาพ | A3.0, ตัวอย่างเต็ม, โจทย์ท้ายบท |
| `cv2.cvtColor` | สลับช่องสีก่อนแสดงภาพ แปลงเป็นความสว่าง หรือเตรียมภาพช่องเดียวสำหรับวาดเส้นสี | `COLOR_BGR2RGB`, `COLOR_BGR2GRAY`, `COLOR_GRAY2BGR` | A3.0, A3.1, A3.7 |
| `cv2.calcHist` | นับพิกเซลตามระดับความสว่าง | ช่อง `[0]`, mask `None`, 256 ช่องในช่วง $[0,256)$ | A3.1 |
| `cv2.threshold` | แยกพิกเซลตามเกณฑ์ | $T$, ค่าสูงสุด 255, `THRESH_BINARY` และตัวเลือก `THRESH_OTSU` | A3.1, A3.7 |
| `cv2.countNonZero` | นับพิกเซลที่ถูกเลือก | mask ทั้งภาพหรือเฉพาะ ROI | A3.1, A3.2, A3.6, A3.7 |
| `cv2.connectedComponentsWithStats` | ระบุชิ้นที่ติดกันและวัดตำแหน่ง ขนาด และพื้นที่ | mask ช่องเดียว, `connectivity=8` | A3.2, A3.6 |
| `cv2.getStructuringElement` | สร้าง kernel สี่เหลี่ยม | `MORPH_RECT`, ขนาด (กว้าง, สูง) | A3.3, A3.6 |
| `cv2.morphologyEx` | เชื่อมชิ้นส่วนด้วย closing หรือทดลองกรองด้วย opening | `MORPH_CLOSE` หรือ `MORPH_OPEN`, kernel | A3.3, A3.6 |
| `cv2.findContours` | หาเส้นขอบนอก | `RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE` | A3.3, A3.6, A3.7 |
| `cv2.contourArea` | วัดพื้นที่ภายในเส้นขอบเพื่อจัดอันดับ | contour ที่ต้องการวัด | A3.3, A3.7 |
| `cv2.boundingRect` | หากรอบขนานแกน | contour ที่เลือก | A3.3, A3.6, A3.7 |
| `cv2.rectangle`, `cv2.putText` | วาดกรอบและเขียนป้าย | พิกัดมุมกรอบหรือตำแหน่งข้อความ สี และความหนา | A3.3 (กรอบและป้าย), A3.7 (กรอบ) |
| `cv2.bitwise_and`, `cv2.bitwise_not` | คงสีภาพตาม mask หรือกลับค่า mask | ภาพตัดกับ `mask=crop_mask` สำหรับการคงสี และ `crop_mask` สำหรับการกลับค่า | A3.4 |
| `cv2.copyMakeBorder` | เติมกรอบสีเทารอบแผงขยายขอบขวา | `BORDER_CONSTANT`, `value=128`, หนาด้านละ 1 พิกเซล | A3.6 |
| `cv2.convertScaleAbs` | ปรับความสว่างและจำกัดผลให้อยู่ในช่วง 8 บิต | ตัวคูณ `alpha`, ค่าชดเชย `beta=0` | A3.7 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| ได้พิกเซลขาวจำนวนมาก แต่รวมพื้นหลังด้วย | ตัดสินจากยอดพิกเซลทั้งภาพอย่างเดียว | เปิด mask เทียบภาพถ่าย แล้วดูว่าพิกเซลขาวอยู่บนบรรทัดที่ต้องการหรือไม่ |
| ตัดได้ตรงบรรทัดแต่เส้นอักษรติดกัน | ใช้ mask หลัง closing เป็นภาพสำหรับตัด | ใช้ก้อนหลัง closing หากรอบ แล้วนำกรอบไปตัด mask ที่กรองแล้วก่อน closing |
| เลือกกรอบไม่ได้เมื่อภาพมืด หรือได้กรอบบนพื้นหลังเมื่อภาพสว่าง | เลือก contour อันดับแรกทันที | ตรวจว่ารายการมี contour ก่อนเลือก แล้วตรวจตำแหน่งกรอบ หากทราบแนวบรรทัดคร่าว ๆ ลองใช้ Otsu ใน ROI หรือใช้ adaptive threshold ซึ่งเลือกเกณฑ์จากเพื่อนบ้านของแต่ละพิกเซล (บทที่ 9) |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้จากโฟลเดอร์ `notebooks` ฟังก์ชัน `extract_text` รับภาพสี โดยปรับเกณฑ์ความสว่าง ขนาด kernel และระยะเผื่อขอบได้ ผลลัพธ์คือกรอบก่อนเผื่อขอบและภาพข้อความตัวดำบนพื้นขาว หากไม่พบ contour ฟังก์ชันคืน `None` ทั้งสองค่า

```python
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_DIR = "../../images"


def extract_text(image, threshold=235, kernel_size=(25, 11), pad=8):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area >= 20 and h < 150 and x + w < width - 1:
            clean[labels == i] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    grouped = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    box = cv2.boundingRect(max(contours, key=cv2.contourArea))
    x, y, w, h = box
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(width, x + w + pad)
    y1 = min(height, y + h + pad)
    return box, cv2.bitwise_not(clean[y0:y1, x0:x1])


source_path = os.path.join(IMAGE_DIR, "thai_text1.jpg")
source = cv2.imread(source_path)
if source is None:
    raise FileNotFoundError(f"อ่านภาพไม่ได้ที่ {source_path}")
selected_box, text_image = extract_text(source)
if text_image is None:
    print("ไม่พบกรอบบรรทัดข้อความ")
else:
    print(f"กรอบ {selected_box} | กว้าง × สูง = {text_image.shape[1]} × {text_image.shape[0]} px")
    plt.imshow(text_image, cmap="gray", vmin=0, vmax=255)
    plt.axis("off")
    plt.show()
```

เมื่อรันกับ `thai_text1.jpg` ได้กรอบ $({{app3.line_bbox_x}},{{app3.line_bbox_y}},{{app3.line_bbox_w}},{{app3.line_bbox_h}})$ และภาพข้อความกว้าง {{app3.crop_width}} สูง {{app3.crop_height}} พิกเซล ตรงกับการรันแยกขั้นใน A3.3 และ A3.4

### โจทย์ท้ายบท

เปิด `word.jpg` และ `test_noise.jpg` เทียบขนาดภาพ ลักษณะตัวอักษร และจุดรบกวนก่อนเลือกเกณฑ์

1. ภาพ `word.jpg` ขนาด {{app3.word_width}} × {{app3.word_height}} พิกเซลมีตัวอักษรเข้มบนพื้นสว่าง ใช้ `THRESH_BINARY_INV` ให้พิกเซลที่มืดกว่าหรือเท่ากับเกณฑ์เป็นขาว เปรียบเทียบการตั้งเกณฑ์เองกับการให้ Otsu เลือก แล้วปรับพื้นที่ขั้นต่ำและสังเกตว่าส่วนใดของตัวอักษรหายไป (บทที่ 9)
2. ทำซ้ำกับ `test_noise.jpg` ลองใช้ `medianBlur` ซึ่งแทนค่าพิกเซลด้วยค่ามัธยฐานของเพื่อนบ้านก่อนทำ threshold แล้วเปรียบเทียบจุดรบกวนที่ยังเหลือกับความต่อเนื่องของเส้นตัวอักษร (บทที่ 10)
3. กลับไปที่ `thai_text1.jpg` จำกัด ROI ที่แถว `535:590` แล้วดึงบรรทัดล่างด้วย `THRESH_BINARY_INV` ที่เกณฑ์ 85 เทียบกับ black hat ซึ่งนำภาพหลัง closing ลบภาพเดิมเพื่อเน้นส่วนมืดขนาดเล็ก นับชิ้นส่วนของแต่ละวิธีและตรวจว่าอ่านได้ครบทั้งบรรทัดหรือไม่ (บทที่ 12)

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์สุดท้ายรวบรวมค่าจากการทดลองและขนาดภาพฝึกที่ใช้อ้างอิง แล้วใช้ `json.dump` เขียนลงไฟล์ `../results/app3.json` เมื่อรันจากโฟลเดอร์ `notebooks`

> **ลองรัน:** เปิด `notebooks/app3_thai_text.ipynb` แล้วรันตั้งแต่ A3.0 ถึงหัวข้อสุดท้ายตามลำดับ

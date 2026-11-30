## แอปพลิเคชัน 2 — เครื่องสแกนเอกสาร

> **โจทย์:** จะเปลี่ยนภาพถ่ายใบงานที่วางเอียง (`scan1.jpg`) ให้เป็นภาพหน้าตรงพื้นขาวที่ยังอ่านเส้นตารางและลายมือดินสอได้อย่างไร และจะเกิดอะไรขึ้นเมื่อนำวิธีเดียวกันไปใช้กับภาพหนังสือกาง (`scan.jpeg`)?

Notebook: [notebooks/app2_document_scanner.ipynb](notebooks/app2_document_scanner.ipynb) · สไลด์: {{deck.app2_link}}

**แผนที่ของบท** จับคู่หัวข้อกับเซลล์ที่ใช้ตรวจผลในโน้ตบุ๊ก

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A2.0 | `## A2.0 เตรียมเครื่องมือ` | เวอร์ชันเครื่องมือและภาพใบงานต้นฉบับ | `cv2.imread` · `cv2.cvtColor` |
| ภาพรวม | `## ภาพรวมของ pipeline` | ข้อมูลที่แต่ละขั้นส่งต่อ | — |
| A2.1 | `## A2.1 ขั้นที่ 1 — ลดพื้นผิวรบกวนและหาขอบ` | เส้นขอบก่อนและหลังขยาย | `cv2.GaussianBlur` · `cv2.Canny` · `cv2.dilate` |
| A2.2 | `## A2.2 ขั้นที่ 2 — เลือกกรอบกระดาษและเรียงมุม` | กรอบกระดาษและป้ายชื่อมุม | `cv2.findContours` · `cv2.approxPolyDP` |
| A2.3 | `## A2.3 ขั้นที่ 3 — ดึงใบงานให้เป็นภาพหน้าตรง` | เส้นตารางหลังดึงมุมกระดาษ | `cv2.getPerspectiveTransform` · `cv2.warpPerspective` |
| A2.4 | `## A2.4 ขั้นที่ 4 — แยกเส้นตารางและลายมือออกจากพื้นกระดาษ` | ลายมือช่องเดียวกันเมื่อใช้เกณฑ์สองวิธี | `cv2.threshold` · `cv2.adaptiveThreshold` |
| A2.5 | `## A2.5 สรุปผลลัพธ์ของใบงาน` | ค่าที่วัดได้และภาพที่ใช้ตรวจแต่ละค่า | `np.unique` |
| A2.6 | `## A2.6 ผลของการตัดแต่ละขั้น` | กรอบ ขนาด และระดับเทาเมื่อเปลี่ยนทีละขั้น | `cv2.contourArea` · `np.unique` |
| A2.7 | `## A2.7 กรณีที่วิธีนี้ล้มเหลว` | เส้นขอบที่ตรวจพบบนภาพหนังสือกาง | `cv2.drawContours` · `cv2.contourArea` |
| ข้อผิดพลาด | `## ข้อผิดพลาดที่พบบ่อย` | วิธีตรวจมุม กรอบ และลายมือ | — |
| ตัวอย่างเต็ม | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | ภาพสแกนจากเซลล์เดียว | `scan_document` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | โจทย์หาเส้นขอบและเปรียบเทียบลายมือ | `cv2.HoughLinesP` · `cv2.adaptiveThreshold` |
| บันทึกผล | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์ค่าที่วัดได้จากใบงานและหนังสือ | `json.dump` |

### A2.0 เตรียมเครื่องมือ

เปิดโน้ตบุ๊กจาก `week02/notebooks` เพื่อให้อ่านภาพใน `../../images` ได้ ฟังก์ชัน `cv2.imread` อ่านภาพสีเป็นอาร์เรย์ที่มีสองแกนแรกเป็นแถวและคอลัมน์ตามลำดับ แต่ละพิกเซลมีช่องสีน้ำเงิน เขียว แดง (BGR) ซึ่งในภาพนี้มีค่าช่องละ 0 ถึง 255

Matplotlib แสดงภาพสีตามลำดับแดง เขียว น้ำเงิน (RGB) ฟังก์ชัน `show` ของโน้ตบุ๊กจึงเรียก `cv2.cvtColor` เพื่อสลับช่องสีก่อนแสดง อ่านภาพต้นฉบับจาก `IMAGE_DIR` เก็บภาพผลใน `OUTPUT_DIR` และบันทึกค่าที่วัดได้ใน `RESULT_FILE` โดยอ้างพาธจากโฟลเดอร์โน้ตบุ๊ก เมื่อกำหนด `save` ฟังก์ชัน `show` จะบันทึกภาพรวม

```python
import os
import json

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

IMAGE_DIR = "../../images"
```

อ่านใบงานและหาขนาดจากสองแกนแรกของอาร์เรย์

```python
sheet_path = os.path.join(IMAGE_DIR, "scan1.jpg")
sheet = cv2.imread(sheet_path)
if sheet is None:
    raise FileNotFoundError(f"อ่านภาพใบงานไม่ได้จาก {sheet_path}")
image_height, image_width = sheet.shape[:2]
print(f"ใบงานกว้าง {image_width} พิกเซล สูง {image_height} พิกเซล")
```

เมื่อรันจะได้ภาพกว้าง {{app2.scan1_width}} พิกเซล สูง {{app2.scan1_height}} พิกเซล ให้สังเกตมุมกระดาษบนพื้นเข้ม เส้นตารางที่เอียง และเงาที่พาดกลางแผ่น ภาพนี้เป็นจุดอ้างอิงสำหรับตรวจทั้งตำแหน่งมุมและความชัดของลายมือ

### ภาพรวมของ pipeline

Pipeline คือลำดับการประมวลผลที่ขั้นหนึ่งส่งผลให้อีกขั้น เครื่องสแกนเก็บภาพสีต้นฉบับไว้ดึงให้ตรงหลังจากหามุมได้แล้ว

| ขั้น | สิ่งที่ทำ | ผลที่ส่งต่อ |
|---|---|---|
| 1 | แปลงภาพสีเป็นระดับเทา ลดลายพื้นผิว หาเส้นขอบและขยายเส้น | ภาพที่เส้นขอบเป็นสีขาว |
| 2 | ตามเส้นขอบ เลือกกรอบกระดาษ และเรียงจุดยอด | พิกัดมุมตามตำแหน่งบนแผ่น |
| 3 | จับคู่มุมกระดาษกับกรอบสี่เหลี่ยม แล้วดึงภาพสีต้นฉบับให้เต็มกรอบ | ใบงานสีหน้าตรง |
| 4 | เทียบความสว่างของแต่ละพิกเซลกับบริเวณรอบข้าง | เส้นตารางและลายมือบนพื้นขาว |

### A2.1 ขั้นที่ 1 — ลดพื้นผิวรบกวนและหาขอบ

เราต้องตามขอบกระดาษท่ามกลางลายโต๊ะและเส้นภายในใบงาน เริ่มจากแปลงภาพสีเป็นความสว่างช่องเดียว (บทที่ 2 และบทที่ 4) แล้วใช้ `GaussianBlur` เฉลี่ยความสว่างในหน้าต่าง $5\times5$ โดยให้น้ำหนักตรงกลางมากกว่าเพื่อนบ้าน ค่าเบี่ยงเบนมาตรฐาน 0 ให้ OpenCV เลือกค่าตามขนาดหน้าต่าง (บทที่ 10)

`Canny` หาตำแหน่งที่ความสว่างเปลี่ยนเร็ว เกณฑ์สูง 150 ระบุขอบแรง เกณฑ์ต่ำ 50 ช่วยเก็บขอบที่อ่อนกว่าเมื่อเชื่อมกับขอบแรง (บทที่ 11) ภาพขอบ $E$ มีค่า 255 บนเส้นและ 0 บนพื้น ให้ $K$ เป็นชุดตำแหน่งสัมพัทธ์ $(u,v)$ ในหน้าต่าง $5\times5$ รอบพิกเซล $(x,y)$ ฟังก์ชัน `dilate` ให้ค่าใหม่ $D(x,y)$ เป็นค่าสูงสุดในหน้าต่าง จึงอาจเชื่อมช่วงที่เส้นขาดเล็กน้อยได้ (บทที่ 12)

$$D(x,y)=\max_{(u,v)\in K} E(x+u,y+v). \tag{A2.1}$$

ตัวอย่างเช่น จุดขาวจุดเดียวบนพื้นดำที่อยู่ห่างจากริมภาพจะขยายเป็นพื้นที่ขาว $5\times5=25$ พิกเซลในหนึ่งรอบ ใช้ `countNonZero` นับพิกเซลที่ต่างจากศูนย์เพื่อเทียบพื้นที่ขอบก่อนและหลังขยาย

```python
def find_edges(gray_image, kernel):
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    expanded = cv2.dilate(edges, kernel, iterations=1)  # สูตร (A2.1): D จาก E
    return blurred, edges, expanded


dilate_kernel = np.ones((5, 5), dtype=np.uint8)
single_pixel = np.zeros((7, 7), dtype=np.uint8)
single_pixel[3, 3] = 255
expanded_pixel = cv2.dilate(single_pixel, dilate_kernel, iterations=1)
print("พิกเซลขาวจากจุดเดี่ยวหลังขยาย =", cv2.countNonZero(expanded_pixel))

gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
blurred, edges, expanded = find_edges(gray, dilate_kernel)
edge_pixels = cv2.countNonZero(edges)
expanded_pixels = cv2.countNonZero(expanded)
```

![ภาพใบงานต้นฉบับ ภาพเทาหลังเบลอ ขอบที่ได้จาก Canny และขอบหลังขยาย](images/results/app2_edges_contours.png)

แผง Canny ขยายเส้นเพื่อแสดงผลเท่านั้น จำนวนพิกเซลก่อนขยายวัดจากขอบเดิม เมื่อส่งขอบเดิมเข้า `dilate` ด้วยหน้าต่าง $5\times5$ ทั้งขอบกระดาษและเส้นตารางหนาขึ้นดังแผงขวาสุด จำนวนพิกเซลขอบเพิ่มจาก {{app2.canny_edge_px}} เป็น {{app2.dilated_edge_px}} พิกเซล ขั้นถัดไปจึงต้องแยกกรอบกระดาษออกจากเส้นภายใน

### A2.2 ขั้นที่ 2 — เลือกกรอบกระดาษและเรียงมุม

Contour คือลำดับจุดตามขอบของบริเวณในภาพ ใช้ `findContours` เก็บทุกเส้นโดยไม่แยกชั้น (`RETR_LIST`) และเก็บเฉพาะปลายของช่วงเส้นตรง (`CHAIN_APPROX_SIMPLE`) จากนั้นเรียงตามพื้นที่ที่วัดด้วย `contourArea` จากมากไปน้อย แล้วตรวจสิบอันดับแรก (บทที่ 13)

ให้ $P$ เป็นความยาวรอบเส้นปิดที่วัดด้วย `arcLength` และ $W,H$ เป็นความกว้างและความสูงของภาพ ฟังก์ชัน `approxPolyDP` ย่อเส้นเป็นรูปหลายเหลี่ยมด้วยระยะคลาดเคลื่อน $\epsilon$ เลือกเส้นแรกที่ **รูปหลังย่อมีสี่จุดยอด** และ **พื้นที่ของ contour ก่อนย่อ** มากกว่าเกณฑ์ $A_{\min}$

$$\epsilon=0.02P,\qquad A_{\min}=0.10WH \tag{A2.2}$$

จุดยอดอาจเริ่มที่มุมใดก็ได้ ให้ $x$ เพิ่มไปทางขวาและ $y$ เพิ่มลงล่าง คำนวณผลรวม $s_i$ และผลต่าง $d_i$ ของพิกัดจุดที่ $i$ ตามสูตร

$$s_i=x_i+y_i,\qquad d_i=y_i-x_i. \tag{A2.3}$$

สำหรับใบงานนี้ มุมบนซ้าย (TL) มี $s$ ต่ำสุด มุมบนขวา (TR) มี $d$ ต่ำสุด มุมล่างขวา (BR) มี $s$ สูงสุด และมุมล่างซ้าย (BL) มี $d$ สูงสุด เช่น จุด $(7,2),(3,0),(1,6),(5,8)$ ให้ $s=(9,3,7,13)$ และ $d=(-5,-3,5,3)$ จึงเรียงได้ $(3,0),(7,2),(5,8),(1,6)$ ตามลำดับ TL, TR, BR, BL

วิธีเรียงมุมนี้เสริมจากบทที่ 13 เมื่อกระดาษหมุนใกล้ $45^\circ$ ค่าอาจเสมอหรือใกล้กันจนสลับมุมได้ โค้ดใช้ `argmin` และ `argmax` หาดัชนีของค่าน้อยสุดและมากสุด แล้วตรวจว่าดัชนีไม่ซ้ำก่อนส่งมุมไปใช้

```python
def order_corners(points):
    x, y = points.T
    s = x + y  # สูตร (A2.3)
    d = y - x  # สูตร (A2.3)
    indices = [s.argmin(), d.argmin(), s.argmax(), d.argmax()]
    if len(set(indices)) < 4:
        raise ValueError("การเรียงมุมเลือกจุดซ้ำ จึงจับคู่มุมกระดาษไม่ได้")
    return points[indices], s, d


def approximate(contour):
    P = cv2.arcLength(contour, True)  # รวมด้านปิดกลับจุดเริ่ม
    epsilon = 0.02 * P  # สูตร (A2.2)
    return cv2.approxPolyDP(contour, epsilon, True)


def select_quad(edge_image):
    contours, _ = cv2.findContours(edge_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    ranked = sorted(contours, key=cv2.contourArea, reverse=True)
    H, W = edge_image.shape
    A_min = 0.10 * W * H  # สูตร (A2.2)
    for contour in ranked[:10]:
        polygon = approximate(contour)
        if len(polygon) == 4 and cv2.contourArea(contour) > A_min:
            return ranked, polygon, A_min
    return ranked, None, A_min


example_points = np.array([[7, 2], [3, 0], [1, 6], [5, 8]])
example_corners, example_s, example_d = order_corners(example_points)
print("ตัวอย่าง s =", example_s.tolist(), "d =", example_d.tolist())
print("มุมตัวอย่าง TL, TR, BR, BL =", example_corners.tolist())

contours, sheet_quad, min_area = select_quad(expanded)
if sheet_quad is None:
    raise ValueError("ไม่พบกรอบสี่มุมที่ผ่านเกณฑ์พื้นที่ในภาพใบงาน")
corners, _, _ = order_corners(sheet_quad.reshape(4, 2).astype(np.float32))
quad_area = cv2.contourArea(sheet_quad)
quad_pct = 100 * quad_area / (image_width * image_height)
```

![เส้นขอบสามอันดับแรกและกรอบใบงานที่ติดป้ายกำกับมุม](images/results/app2_quad_corners.png)

จาก {{app2.total_contours_scan1}} contour ภาพซ้ายแสดงสามเส้นที่ล้อมพื้นที่มากที่สุด สังเกตว่ามีทั้งขอบกระดาษและขอบตาราง ภาพขวาแสดงกรอบสีเขียวที่เลือกและจุดแดงคนละมุม เมื่อตรวจป้ายตามขอบรอบแผ่นแล้วจึงนำมุมไปจับคู่ พื้นที่ที่รายงานวัดจาก **รูปสี่เหลี่ยมหลังย่อ** ได้ {{app2.doc_quad_area:.1f}} px² หรือ {{app2.doc_quad_area_pct:.4f}}% ของพื้นที่ภาพต้นฉบับ

### A2.3 ขั้นที่ 3 — ดึงใบงานให้เป็นภาพหน้าตรง

ต้องกำหนดขนาดกรอบปลายทางก่อนจับคู่มุม ให้ $u,v$ เป็นจุดปลายของด้านหนึ่ง และ $L(u,v)$ เป็นระยะทางตรงระหว่างสองจุด วัดด้านบนและล่างเป็น $w_t,w_b$ และด้านซ้ายและขวาเป็น $h_l,h_r$ ตามลำดับ

$$L(u,v)=\sqrt{(x_u-x_v)^2+(y_u-y_v)^2}. \tag{A2.4}$$

เลือกด้านที่ยาวกว่าของแต่ละคู่แล้วปัดลงเป็นความกว้าง $W_o$ และความสูง $H_o$ วิธีนี้ประมาณขนาดจากภาพถ่าย หากต้องการสัดส่วนจริงของกระดาษต้องมีข้อมูลเพิ่ม เช่น ขนาดแผ่นที่ทราบอยู่แล้ว

$$W_o=\lfloor\max(w_t,w_b)\rfloor,\qquad H_o=\lfloor\max(h_l,h_r)\rfloor. \tag{A2.5}$$

ลองใช้มุมตัวอย่างจาก A2.2 ด้านบนจาก $(3,0)$ ถึง $(7,2)$ ยาว $\sqrt{4^2+2^2}=\sqrt{20}$ เท่ากับด้านล่าง ส่วนด้านซ้ายจาก $(3,0)$ ถึง $(1,6)$ ยาว $\sqrt{(-2)^2+6^2}=\sqrt{40}$ เท่ากับด้านขวา เมื่อปัดลงได้ $W_o=4$ และ $H_o=6$ พิกเซล ดัชนีเริ่มที่ศูนย์ มุมขวาล่างปลายทางจึงอยู่ที่ $(3,5)$

`getPerspectiveTransform` สร้างเมทริกซ์แปลงมุมมองของระนาบ (homography) ขนาด $3\times3$ จากคู่มุมในลำดับเดียวกัน จากนั้น `warpPerspective` หาตำแหน่งในภาพสีต้นฉบับที่ตรงกับแต่ละพิกเซลปลายทาง แล้วประมาณค่าสีจากพิกเซลใกล้เคียง (บทที่ 6)

```python
def warp_sheet(image, ordered):
    tl, tr, br, bl = ordered
    w_t = np.linalg.norm(tr - tl)  # สูตร (A2.4)
    w_b = np.linalg.norm(br - bl)
    h_l = np.linalg.norm(tl - bl)
    h_r = np.linalg.norm(tr - br)
    W_o = int(max(w_t, w_b))  # สูตร (A2.5)
    H_o = int(max(h_l, h_r))  # สูตร (A2.5)
    right = W_o - 1
    bottom = H_o - 1
    target = np.float32([[0, 0], [right, 0], [right, bottom], [0, bottom]])
    transform = cv2.getPerspectiveTransform(ordered, target)
    warped = cv2.warpPerspective(image, transform, (W_o, H_o))
    return warped, (w_t, w_b, h_l, h_r), target


warped, lengths, target = warp_sheet(sheet, corners)
out_height, out_width = warped.shape[:2]
```

![ตำแหน่งมุมบนภาพถ่ายและภาพสีของใบงานหลังดึงมุม](images/results/app2_perspective_warp.png)

เมื่อวัดจากมุมใบงานจริง ด้านล่างยาวกว่าด้านบนและด้านซ้ายยาวกว่าด้านขวา เมื่อปัดความยาวสองด้านนี้ลง ภาพขวามีขนาด {{app2.warped_width}} × {{app2.warped_height}} พิกเซล เส้นตารางเกือบขนานกับขอบภาพแล้ว แต่ยังเห็นแถบเข้มแคบ ๆ ที่ริมกระดาษและเงาตามรอยพับกลางแผ่น ขั้นถัดไปจึงต้องคำนึงถึงความสว่างที่ต่างกันบนหน้าเดียวกัน

### A2.4 ขั้นที่ 4 — แยกเส้นตารางและลายมือออกจากพื้นกระดาษ

เปรียบเทียบการแบ่งภาพขาวดำสองวิธีบนภาพเทาหน้าตรงเดียวกัน (บทที่ 9) วิธี Otsu ใช้ `threshold` เลือกเกณฑ์ $T$ ค่าเดียวจากการกระจายความสว่างทั้งภาพ โดยให้ความแปรปรวนภายในสองกลุ่มรวมแบบถ่วงน้ำหนักต่ำที่สุด ส่วน `adaptiveThreshold` เลือกเกณฑ์ให้แต่ละพิกเซลจากพื้นกระดาษรอบตำแหน่งนั้น

ให้ $I$ เป็นความสว่างของพิกเซล $m$ เป็นค่าเฉลี่ยถ่วงน้ำหนักแบบ Gaussian ในหน้าต่าง $25\times25$ ที่แปลงกลับเป็นจำนวนเต็ม 8 บิต และ $C=12$ เป็นค่าที่ลบออกจากค่าเฉลี่ย ผลขาวดำ $B$ เป็น 255 เมื่อสว่างกว่าเกณฑ์ และเป็น 0 ในกรณีอื่น

$$T=m-C,\qquad B=\begin{cases}255 & I>T,\\0 & I\leq T.\end{cases} \tag{A2.6}$$

บนพื้นเรียบที่ทุกพิกเซลมีค่า 180 จะได้ $m=180$ และ $T=180-12=168$ พิกเซลตรงกลางจึงเป็นสีขาว เมื่อตรวจภาพใบงาน ให้ $n$ เป็นจำนวนพิกเซลดำทั้งภาพรวมขอบ และ $N$ เป็นจำนวนพิกเซลทั้งหมด สัดส่วนดำ $p$ ในหน่วยร้อยละคำนวณได้ดังนี้

$$p=100n/N. \tag{A2.7}$$

```python
def adaptive_binary(gray_image):
    return cv2.adaptiveThreshold(  # สูตร (A2.6)
        gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 12
    )


flat_patch = np.full((25, 25), 180, dtype=np.uint8)
local_mean = int(cv2.GaussianBlur(flat_patch, (25, 25), 0)[12, 12])
center_binary = adaptive_binary(flat_patch)[12, 12]
print(f"พื้นเรียบ m = {local_mean}, T = {local_mean - 12}, B = {center_binary}")

warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
otsu_threshold, otsu_image = cv2.threshold(warped_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
adaptive_image = adaptive_binary(warped_gray)
otsu_black = np.count_nonzero(otsu_image == 0)
adaptive_black = np.count_nonzero(adaptive_image == 0)
otsu_pct = 100 * otsu_black / otsu_image.size  # สูตร (A2.7)
adaptive_pct = 100 * adaptive_black / adaptive_image.size  # สูตร (A2.7)
```

![ภาพเทาหน้าตรงเทียบกับผลขาวดำจาก Otsu และเกณฑ์เฉพาะบริเวณ](images/results/app2_threshold_compare.png)

ดูคำตอบดินสอหลังเครื่องหมายเท่ากับในช่องซ้ายบน ภาพ Otsu ตรงกลางใช้เกณฑ์ {{app2.otsu_threshold}} และเหลือรอยดินสอขาดช่วง ส่วนภาพ adaptive ทางขวายังอ่านคำตอบเป็น “13” และเห็นเส้นตารางต่อเนื่องกว่า พิกเซลดำที่นับได้ {{app2.otsu_black_pct:.4f}}% และ {{app2.adaptive_black_pct:.4f}}% ตามลำดับ รวมแถบดำริมขวาด้วย จึงต้องดูตำแหน่งของเส้นประกอบการประเมินความชัด

### A2.5 สรุปผลลัพธ์ของใบงาน

เริ่มตรวจจากจำนวนมุมที่นับด้วยตาบนต้นฉบับ แล้วใช้ `np.unique` นับคู่พิกัดที่ต่างกันในผลจาก A2.2 สำหรับพื้นที่และสัดส่วนดำ ต้องระวังว่าตัวหารมาจากคนละภาพ เช่น ในสูตร (A2.7) จำนวนพิกเซลทั้งหมดของใบงานหน้าตรงเท่ากับ $N={{app2.warped_width}}\times{{app2.warped_height}}$ ไม่ว่าจะแบ่งขาวดำด้วยวิธีใด

```python
visible_corners = 4  # นับด้วยตาจากภาพต้นฉบับใน A2.0
distinct_corners = len(np.unique(corners, axis=0))
```

| รายการตรวจ | ผลจากโปรแกรม | แหล่งที่วัดหรือวิธีตรวจ |
|---|---|---|
| มุมคนละตำแหน่ง | ครบทุกมุมที่เห็นบนแผ่น | นับจากต้นฉบับ แล้วตรวจตำแหน่งจุดแดงใน A2.2 |
| ภาพต้นฉบับ (กว้าง × สูง) | {{app2.scan1_width}} × {{app2.scan1_height}} พิกเซล | อาร์เรย์ที่อ่านจากไฟล์ |
| ขอบก่อนขยาย → หลังขยาย | {{app2.canny_edge_px}} → {{app2.dilated_edge_px}} พิกเซล | ตำแหน่งขาวในภาพขอบแต่ละภาพ |
| พื้นที่กรอบกระดาษ | {{app2.doc_quad_area:.1f}} px² ({{app2.doc_quad_area_pct:.4f}}%) | วัดรูปสี่เหลี่ยมหลังย่อ เทียบกับพื้นที่ภาพต้นฉบับ |
| ภาพหน้าตรง (กว้าง × สูง) | {{app2.warped_width}} × {{app2.warped_height}} พิกเซล | อาร์เรย์หลังดึงมุม |
| พิกเซลดำจาก Otsu | {{app2.otsu_black_pct:.4f}}% | เทียบกับพิกเซลทั้งหมดของภาพหน้าตรง |
| พิกเซลดำจาก adaptive | {{app2.adaptive_black_pct:.4f}}% | ใช้ตัวหารเดียวกับ Otsu |

จำนวนมุมตรงกับที่นับจากต้นฉบับ ส่วนกรอบสีเขียวใน A2.2 ช่วยยืนยันว่ามุมที่ส่งต่อวางอยู่บนขอบกระดาษจริง

### A2.6 ผลของการตัดแต่ละขั้น

ใช้ใบงานและพารามิเตอร์เดิม เปลี่ยนทีละอย่าง แล้วเทียบพื้นที่กรอบ ขนาดภาพ และจำนวนค่าความสว่างที่ต่างกันกับผลเมื่อทำครบทุกขั้น เมื่อส่งภาพเทาให้ `findContours` โดยตรง ทุกตำแหน่งที่มีค่าต่างจากศูนย์ถือเป็นส่วนของวัตถุ การส่งภาพขอบก่อนขยายเป็นอีกการทดลองหนึ่งที่แยกผลของ `dilate` ออกมา

เมื่อตัดการหามุม ให้ใช้มุมภาพทั้งใบแทนมุมกระดาษ ตัวอย่างเช่น ใบงานนี้ให้พื้นที่กรอบ $(W-1)(H-1)=({{app2.scan1_width}}-1)({{app2.scan1_height}}-1)$ px² เพราะวัดระหว่างพิกัดมุมที่เริ่มจากศูนย์ ตัวช่วย `binary_from_quad` เรียงจุดยอดของกรอบที่ส่งเข้าไป ดึงภาพให้ตรง แล้วแบ่งขาวดำ ส่วนการตัดขั้นดึงมุมจะทำภาพขาวดำบนภาพเทาต้นฉบับโดยตรง

```python
def binary_from_quad(image, quad):
    ordered, _, _ = order_corners(quad.reshape(4, 2).astype(np.float32))
    straightened, _, _ = warp_sheet(image, ordered)
    return adaptive_binary(cv2.cvtColor(straightened, cv2.COLOR_BGR2GRAY))


_, gray_quad, _ = select_quad(gray)
_, thin_quad, _ = select_quad(edges)
if gray_quad is None or thin_quad is None:
    raise ValueError("ภาพทดสอบตัดขั้นไม่มีกรอบให้เปรียบเทียบ")
right = image_width - 1
bottom = image_height - 1
frame = np.float32([[0, 0], [right, 0], [right, bottom], [0, bottom]])
gray_scan = binary_from_quad(sheet, gray_quad)
thin_scan = binary_from_quad(sheet, thin_quad)
frame_scan = binary_from_quad(sheet, frame)
unwarped_scan = adaptive_binary(gray)
```

![ใบงานเมื่อทำครบทุกขั้น เทียบกับผลเมื่อตัดหรือแทนแต่ละขั้น](images/results/app2_ablation.png)

แถวบนเรียงจากผลครบทุกขั้น การส่งภาพเทาแทนขอบ และการข้ามการขยายขอบ แถวล่างเรียงจากการใช้มุมภาพทั้งใบ การข้ามการดึงมุม และการข้ามการแยกขาวดำ

| การทดลอง | ผลที่วัดได้ | สิ่งที่เห็นในแผงเปรียบเทียบของโน้ตบุ๊ก |
|---|---|---|
| ครบทุกขั้น | พื้นที่กรอบ {{app2.doc_quad_area:.0f}} px² | ใบงานขาวดำหน้าตรง |
| ตัดขั้น 1 โดยส่งภาพเทา | พื้นที่กรอบ {{app2.ablation_gray_quad_area:.0f}} px² เท่ากับกรอบภาพทั้งใบ | เห็นพื้นรอบใบงานที่ยังเอียง |
| ตัดเฉพาะการขยายในขั้น 1 | พื้นที่กรอบลดเหลือ {{app2.ablation_no_dilate_quad_area:.0f}} px² | ยังได้ใบงานหน้าตรง |
| ตัดขั้น 2 โดยใช้มุมภาพ | ผลลัพธ์กว้าง {{app2.ablation_frame_width}} พิกเซล | เห็นทั้งพื้นรอบกระดาษและใบงานเอียงเหมือนเมื่อส่งภาพเทา |
| ตัดขั้น 3 | ผลลัพธ์กว้าง {{app2.ablation_no_warp_width}} พิกเซล เท่ากับภาพต้นฉบับ | เลือกกรอบได้ แต่ตารางในภาพขาวดำยังเอียง |
| ตัดขั้น 4 | ภาพหน้าตรงมีความสว่าง {{app2.ablation_no_threshold_levels}} ระดับ | ยังเห็นเงากลางแผ่นในภาพเทา |

สำหรับใบงานนี้ การขยายขอบมีผลต่อขนาดกรอบ แม้ตัดขั้นขยายก็ยังหามุมได้ การเลือกกรอบจึงกำหนดว่าภาพจะติดพื้นรอบกระดาษหรือไม่ การดึงมุมกำหนดแนวตาราง ส่วนการแบ่งขาวดำกำหนดว่าภาพยังมีระดับเทาหรือไม่

### A2.7 กรณีที่วิธีนี้ล้มเหลว

เปิดภาพหนังสือกาง `scan.jpeg` แล้วตรวจว่าขอบด้านใดของหน้ากระดาษอยู่ในภาพ ทดสอบเกณฑ์เดียวกับใบงานโดยวัดพื้นที่ของ contour ที่ใหญ่ที่สุดก่อนย่อและนับจุดยอดหลังย่อ พร้อมทำภาพขาวดำจากภาพเทาโดยตรงเพื่อดูผลของแสงแยกจากรูปทรงหน้า

ภาพหนังสือกว้าง {{app2.scan_book_width}} พิกเซล สูง {{app2.scan_book_height}} พิกเซล แทนในสูตร (A2.2) ได้เกณฑ์พื้นที่ $A_{\min}=0.10\times{{app2.scan_book_width}}\times{{app2.scan_book_height}}$ px² หากเส้นที่ล้อมพื้นที่มากที่สุดยังเล็กกว่าเกณฑ์นี้ ก็ไม่มีเส้นใดให้เลือกเป็นกรอบได้

```python
book_path = os.path.join(IMAGE_DIR, "scan.jpeg")
book = cv2.imread(book_path)
if book is None:
    raise FileNotFoundError(f"อ่านภาพหนังสือไม่ได้จาก {book_path}")
book_height, book_width = book.shape[:2]
print(f"ภาพหนังสือกว้าง {book_width} พิกเซล สูง {book_height} พิกเซล")
```

ใช้ภาพหนังสือทดสอบขั้นหาขอบและเลือกกรอบ แล้วเทียบจำนวนจุดยอดกับเกณฑ์สี่มุมของใบงาน

```python
book_gray = cv2.cvtColor(book, cv2.COLOR_BGR2GRAY)
_, _, book_edges = find_edges(book_gray, dilate_kernel)
book_contours, book_quad, book_min_area = select_quad(book_edges)
largest_contour = book_contours[0]
largest_area = cv2.contourArea(largest_contour)
largest_pct = 100 * largest_area / (book_width * book_height)
largest_polygon = approximate(largest_contour)
largest_vertices = len(largest_polygon)
book_marked = book.copy()
cv2.drawContours(book_marked, book_contours[:5], -1, (0, 0, 255), 3)
book_binary = adaptive_binary(book_gray)
```

![หนังสือกาง ขอบหลังขยาย เส้นขอบขนาดใหญ่ และผลแบ่งขาวดำโดยตรง](images/results/app2_failure_scan_jpeg.png)

ภาพซ้ายเห็นข้อความสองหน้า แต่ขอบกระดาษบางส่วนอยู่นอกภาพ เส้นสีแดงในช่องที่สามตามส่วนของข้อความ ตารางเล็ก และสันหนังสือ เส้นที่ใหญ่ที่สุดล้อมพื้นที่ {{app2.scan_book_max_contour_area:.1f}} px² หรือ {{app2.scan_book_max_contour_pct:.4f}}% ของภาพ และย่อได้ {{app2.scan_book_max_contour_vertices}} จุดยอด พื้นที่นี้ต่ำกว่าเกณฑ์ 10% จึงหากรอบสี่มุมสำหรับดึงหน้าไม่ได้ ในช่องขวาสุดพื้นกระดาษขาวขึ้น แต่แนวข้อความยังโค้งเข้าหาสันหนังสือ

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านภาพสี | ตำแหน่งไฟล์ใบงานหรือหนังสือ | A2.0, A2.7 |
| `cv2.cvtColor` | สลับช่องสีเพื่อแสดงผล หรือแปลงเป็นภาพเทา | `COLOR_BGR2RGB`, `COLOR_BGR2GRAY` | A2.0, A2.1, A2.4, A2.6, A2.7 |
| `cv2.GaussianBlur` | เฉลี่ยความสว่างแบบถ่วงน้ำหนัก | ใช้ค่าเบี่ยงเบนมาตรฐาน 0 กับหน้าต่าง $(5,5)$ ก่อนหาขอบ และ $(25,25)$ เพื่อคำนวณค่าเฉลี่ยกลางแผ่น `flat_patch` ในเซลล์ทดสอบเกณฑ์เฉพาะบริเวณของ A2.4 | A2.1, A2.4, A2.7 |
| `cv2.Canny` | หาขอบจากการเปลี่ยนความสว่าง | เกณฑ์ต่ำ 50 และสูง 150 | A2.1, A2.7 |
| `cv2.dilate` | ขยายเส้นขาว | หน้าต่าง $5\times5$ และ `iterations=1` | A2.1, A2.7 |
| `cv2.countNonZero` | นับพิกเซลที่ค่าต่างจากศูนย์ | ภาพขอบก่อนหรือหลังขยาย | A2.1 |
| `cv2.findContours` | ตามขอบของบริเวณ | `RETR_LIST`, `CHAIN_APPROX_SIMPLE` | A2.2, A2.6, A2.7 |
| `cv2.contourArea` | วัดพื้นที่ที่เส้นล้อมไว้ | contour ก่อนย่อหรือรูปหลายเหลี่ยมหลังย่อตามสิ่งที่ต้องการวัด | A2.2, A2.6, A2.7 |
| `cv2.arcLength` | วัดความยาวรอบเส้น | `True` รวมด้านที่ปิดกลับจุดเริ่ม | A2.2, A2.6, A2.7 |
| `cv2.approxPolyDP` | ย่อเส้นปิดเป็นรูปหลายเหลี่ยม | $\epsilon=0.02P$ และ `closed=True` | A2.2, A2.6, A2.7 |
| `cv2.drawContours` | วาดเส้นที่เลือกทับบนภาพ | รายการ contour สี และความหนา | A2.2, A2.7 |
| `cv2.circle`, `cv2.putText` | ทำจุดและติดชื่อที่มุม | พิกัดมุม รัศมีจุด และตำแหน่งป้าย | A2.2 |
| `cv2.getPerspectiveTransform` | หาเมทริกซ์จากคู่มุม | พิกัดต้นทางและปลายทางที่เรียงตรงกัน | A2.3, A2.6 |
| `cv2.warpPerspective` | ดึงภาพสีให้เต็มกรอบ | เมทริกซ์และขนาดปลายทางในลำดับกว้าง สูง | A2.3, A2.6 |
| `cv2.threshold` | แบ่งขาวดำด้วยเกณฑ์ Otsu | ค่าขาว 255 และ `THRESH_BINARY + THRESH_OTSU` | A2.4 |
| `cv2.adaptiveThreshold` | แบ่งขาวดำด้วยเกณฑ์เฉพาะบริเวณ | `ADAPTIVE_THRESH_GAUSSIAN_C`, `THRESH_BINARY`, หน้าต่าง 25 และ $C=12$ | A2.4, A2.6, A2.7 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| พบสี่จุดแต่ภาพกลับด้านหรือบิดไขว้ | มุมต้นทางจับคู่ผิดลำดับ หรือวิธีผลรวมและผลต่างเลือกจุดซ้ำ | ตรวจป้าย TL, TR, BR, BL บนภาพต้นฉบับ จับคู่กับปลายทางตามลำดับเดียวกัน และหยุดก่อนสร้างเมทริกซ์เมื่อพบจุดซ้ำ |
| ดึงภาพแล้วติดพื้นรอบกระดาษ | เลือกกรอบภาพทั้งใบ เช่น เมื่อส่งภาพเทาเข้า `findContours` ใน A2.6 | วาด contour ที่เลือกทับภาพสี ตรวจว่าเส้นตามขอบกระดาษ แล้วใช้กรอบกระดาษดึงภาพ |
| สรุปว่าลายมือชัดขึ้นจากสัดส่วนดำที่สูงขึ้น | ขอบกระดาษ เงา และจุดรบกวนเพิ่มจำนวนพิกเซลดำได้ | เทียบเส้นดินสอในช่องเดียวกันของภาพทั้งสองวิธีตาม A2.4 |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้ได้โดยลำพังจากโฟลเดอร์โน้ตบุ๊ก ฟังก์ชัน `scan_document` รับภาพสีและคืนใบงานขาวดำหน้าตรง หากไม่พบกรอบที่ผ่านเกณฑ์หรือเลือกมุมซ้ำ ฟังก์ชันจะหยุดก่อนดึงภาพและแจ้งสาเหตุด้วย `ValueError`

```python
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

source_path = os.path.join("../../images", "scan1.jpg")

def scan_document(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((5, 5), dtype=np.uint8)
    expanded = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(expanded, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) != 4 or cv2.contourArea(contour) <= 0.10 * gray.size:
            continue
        points = polygon.reshape(4, 2).astype(np.float32)
        x, y = points.T
        s = x + y
        d = y - x
        ordered = points[[s.argmin(), d.argmin(), s.argmax(), d.argmax()]]
        if len(np.unique(ordered, axis=0)) < 4:
            raise ValueError("การเรียงมุมเลือกจุดซ้ำ จึงจับคู่มุมกระดาษไม่ได้")
        tl, tr, br, bl = ordered
        width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        height = int(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br)))
        right = width - 1
        bottom = height - 1
        target = np.float32([[0, 0], [right, 0], [right, bottom], [0, bottom]])
        transform = cv2.getPerspectiveTransform(ordered, target)
        warped = cv2.warpPerspective(image, transform, (width, height))
        gray_page = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        return cv2.adaptiveThreshold(gray_page, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 25, 12)
    raise ValueError("ไม่พบกรอบสี่มุมที่ผ่านเกณฑ์พื้นที่ในภาพ")

source_image = cv2.imread(source_path)
if source_image is None:
    raise FileNotFoundError(f"อ่านภาพไม่ได้จาก {source_path}")
scanned_page = scan_document(source_image)
plt.imshow(scanned_page, cmap="gray", vmin=0, vmax=255)
plt.axis("off")
plt.show()
```

เมื่อรันกับ `scan1.jpg` เซลล์แสดงใบงานขาวดำหน้าตรงขนาด {{app2.warped_width}} × {{app2.warped_height}} พิกเซล เห็นลายมือในตารางบนพื้นขาวเหมือนภาพ adaptive ใน A2.4

### โจทย์ท้ายบท

1. บทที่ 14 ใช้ `cv2.HoughLinesP` ตรวจหาส่วนของเส้นตรง ลองเลือกเส้นที่แทนขอบกระดาษสี่ด้านแล้วหาจุดตัดของด้านที่ประชิดกัน นำมุมไปวาดทับภาพทั้งสองก่อนดึงภาพ และอธิบายว่าด้านใดมีหลักฐานจากภาพพอให้หาจุดตัดได้
2. เปลี่ยนความกว้างหน้าต่างเฉพาะบริเวณ (`blockSize`) เป็น 11, 25 และ 51 พิกเซลบนภาพเทาของใบงานหน้าตรงและหนังสือ ให้คง $C=12$ ก่อน แล้วเลือกขนาดเดียวเพื่อทดลองเปลี่ยน $C$ เปรียบเทียบลายมือช่องเดิมและจุดดำบนบริเวณกระดาษว่าง

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์สุดท้ายรวบรวมค่าจากแต่ละขั้น ตั้งแต่ขนาดใบงานจนถึงผลการตัดขั้นและการทดสอบหนังสือ ค่าที่มีเศษปัดเป็นทศนิยมสี่ตำแหน่งก่อนเขียนลง `../results/app2.json` ด้วย `json.dump`

> **ลองรัน:** เปิด `notebooks/app2_document_scanner.ipynb` แล้วรัน A2.0 ถึง A2.7 ตามลำดับ จากนั้นรันเซลล์ตัวอย่างเต็มเพื่อตรวจภาพสแกนที่ได้

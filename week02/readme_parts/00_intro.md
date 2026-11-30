# Week 02 — OpenCV จากพิกเซลแรกถึงแอปพลิเคชันจริง

**06048303 การเรียนรู้เชิงลึกสำหรับงานคอมพิวเตอร์วิทัศน์ (DEEP LEARNING FOR COMPUTER VISION)**

ผู้สอน: ผศ. ดร.ทัศนัย พลอยสุวรรณ · [tuchsanai@it.kmitl.ac.th](mailto:tuchsanai@it.kmitl.ac.th)

> **คำถามของบท:** ภาพหนึ่งภาพในคอมพิวเตอร์คือตารางตัวเลข บทนี้ตอบว่าเราต้องทำอะไรกับตัวเลขเหล่านั้น จึงจะแยกวัตถุ วัดขนาด นับจำนวน และตรวจหาความผิดปกติในภาพได้ โดยยังไม่ใช้ deep learning

เอกสารและชุดสไลด์นี้อ้างอิงตรงจาก **Jupyter Notebook ทั้ง 25 ไฟล์** ในโฟลเดอร์ [`notebooks/`](notebooks/) (17 บทเรียน + 8 แอปพลิเคชัน) ร่วมกับการบ้าน 6 ข้อใน [`exercises/`](exercises/) และเฉลยใน [`solutions/`](solutions/) ทุกบทเรียงตามลำดับเดียวกัน: **แนวคิดและทฤษฎี → ฟังก์ชันของ OpenCV → โค้ดตัวอย่าง → ผลการทดลองจริง → ข้อผิดพลาดที่พบบ่อย → โจทย์ท้ายบท**

ตัวเลขผลการทดลองทุกตัวในเอกสารและสไลด์มาจากการรัน Notebook จริงด้วย **OpenCV 5.1.0** และเติมอัตโนมัติจาก `results/*.json` (`python tools/build_readme.py` และ `python tools/build_slides.py`) ไม่มีตัวเลขที่พิมพ์ด้วยมือ

## เริ่มที่นี่: ชุดสไลด์ประกอบการสอน 3 ชุด

สไลด์ถูกแบ่งเป็น **3 ชุด HTML แยกตามกลุ่มเนื้อหา** (ชุดละไม่เกิน 95 หน้า · รวม **{{deck.total_slides}} หน้า** · เปิดในเบราว์เซอร์ได้ทันที · กด `→`/`Space` เปลี่ยนหน้า · `O` เปิดสารบัญและสลับชุด · `F` เต็มจอ · คลิกภาพเพื่อขยาย · ทุกหน้าเนื้อหาของบทและแอปมีปุ่มลิงก์ตรงไปยัง Notebook ของบทนั้น):

| ชุด | ไฟล์สไลด์ HTML | จำนวนหน้า | ครอบคลุม | Notebook | การบ้านที่ทำได้หลังจบชุด |
|---|---|---:|---|---|---|
| **ชุดที่ 1** | [week02_Part1_Foundations_Slides.html](week02_Part1_Foundations_Slides.html) | {{deck.d1_count}} | [ภาค A](#part-a)–[ภาค B](#part-b) (บทที่ 1–8): พื้นฐานภาพ พิกเซล สี Histogram เรขาคณิต การวาด และ Mask | 8 ไฟล์ (`01`–`08`) | พื้นฐานสำหรับทุกข้อ |
| **ชุดที่ 2** | [week02_Part2_Filters_Advanced_Slides.html](week02_Part2_Filters_Advanced_Slides.html) | {{deck.d2_count}} | [ภาค C](#part-c)–[ภาค D](#part-d) (บทที่ 9–17): Thresholding, Convolution, Edges, Morphology, Contours, Hough, Segmentation, Features และวิดีโอ | 9 ไฟล์ (`09`–`17`) | ทำได้ครบ HW 1–6 (หลังจบภาค C ทำ HW 1, 2, 4, 5 ได้ทันที) |
| **ชุดที่ 3** | [week02_Part3_Applications_Slides.html](week02_Part3_Applications_Slides.html) | {{deck.d3_count}} | [ภาค E](#part-e) (แอปพลิเคชัน 1–8) + การบ้าน 6 ข้อ + ตารางเลือกเทคนิค + ข้อจำกัด Classical CV | 8 ไฟล์ (`app1`–`app8`) | เทียบแนวคิด HW 3↔App1, HW 6↔App2, HW 4↔App3, HW 5↔App4 |

## เป้าหมายการเรียนรู้

เมื่อจบบทนี้ ผู้เรียนจะ

1. อธิบายได้ว่าภาพดิจิทัลถูกเก็บเป็น array อย่างไร และอ่านค่า shape, dtype และพิกัดของพิกเซลได้ถูกต้อง
2. อ่าน แสดง แก้ไข และบันทึกภาพด้วย OpenCV และรู้สาเหตุของข้อผิดพลาดที่พบบ่อย เช่น สีเพี้ยนจาก BGR และค่าล้นของ `uint8`
3. เลือก color space, threshold, ฟิลเตอร์ และ morphology ให้ตรงกับปัญหา และอธิบายได้ว่าแต่ละตัวคำนวณอย่างไร
4. หา contour วัดรูปทรง หาเส้นตรงและวงกลม และแยกวัตถุที่ติดกันได้
5. ต่อเทคนิคหลายตัวเป็น pipeline เพื่อแก้โจทย์จริง และบอกได้ว่า pipeline นั้นล้มเหลวเมื่อใด
6. อธิบายข้อจำกัดของ classical computer vision ซึ่งเป็นเหตุผลของการเรียน deep learning ในสัปดาห์ถัดไป

## การเตรียมเครื่อง

```bash
pip install "opencv-python>=5.1" numpy matplotlib jupyter pillow
```

```python
import cv2
print(cv2.__version__)   # เอกสารนี้ทดสอบกับ 5.1.0
```

- เอกสารและ Notebook ทั้งหมดทดสอบกับ **OpenCV 5.1.0** (หากใช้ OpenCV 4.x โค้ดส่วนใหญ่รันได้ แต่จุดเล็กน้อยต่างกัน เช่น บทที่ 7 ใช้ `cv2.FontFace` ของ OpenCV 5 พร้อม Pillow เป็นทางสำรอง และ `cv2.calcHist` ของ OpenCV 5.1 คืน `(256,)` แทน `(256, 1)`)
- Notebook ทั้ง 25 ไฟล์อยู่ใน [`notebooks/`](notebooks/) และรันได้ทันทีหลัง clone รีโปโดยเปิดจากโฟลเดอร์ `week02/notebooks`
- ภาพทดลองหลักอยู่ในโฟลเดอร์ [`images/`](../images/) ของรีโป (Notebook อ้างด้วย `../../images`) และภาพสังเคราะห์ 3 ภาพอยู่ใน [`images/data/`](images/data/)
- Notebook แสดงภาพด้วย `matplotlib` เพราะ `cv2.imshow` ต้องใช้หน้าต่างระบบปฏิบัติการ จึงใช้ไม่ได้บน Jupyter server หรือ Google Colab

## แผนที่ของบท

คลิกที่คอลัมน์ **Notebook** เพื่อเปิดโค้ดรันจริง หรือคลิกที่คอลัมน์ **สไลด์** เพื่อกระโดดไปยังหน้าเริ่มต้นของบทนั้นในชุดสไลด์ HTML ทันที

| ภาค | บท / แอป | หัวข้อ | Notebook | สไลด์ (ตรงหน้า) |
|---|---|---|---|---|
| **[A ภาพคืออะไร](#part-a)** | บทที่ 1 | ภาพดิจิทัลคืออะไร | [01_what_is_an_image.ipynb](notebooks/01_what_is_an_image.ipynb) | {{deck.ch01_link}} |
| | บทที่ 2 | อ่าน แสดง และบันทึกภาพ | [02_read_show_save.ipynb](notebooks/02_read_show_save.ipynb) | {{deck.ch02_link}} |
| | บทที่ 3 | เข้าถึงและแก้ค่าพิกเซล | [03_pixels_and_arithmetic.ipynb](notebooks/03_pixels_and_arithmetic.ipynb) | {{deck.ch03_link}} |
| **[B สี รูปทรง และการจัดวาง](#part-b)** | บทที่ 4 | Grayscale และ Color Space | [04_color_spaces.ipynb](notebooks/04_color_spaces.ipynb) | {{deck.ch04_link}} |
| | บทที่ 5 | Histogram | [05_histogram.ipynb](notebooks/05_histogram.ipynb) | {{deck.ch05_link}} |
| | บทที่ 6 | การแปลงเชิงเรขาคณิต | [06_geometric_transforms.ipynb](notebooks/06_geometric_transforms.ipynb) | {{deck.ch06_link}} |
| | บทที่ 7 | วาดรูปและเขียนข้อความ | [07_drawing.ipynb](notebooks/07_drawing.ipynb) | {{deck.ch07_link}} |
| | บทที่ 8 | Bitwise และ Mask | [08_bitwise_and_masks.ipynb](notebooks/08_bitwise_and_masks.ipynb) | {{deck.ch08_link}} |
| **[C ฟิลเตอร์และโครงสร้างของภาพ](#part-c)** | บทที่ 9 | Thresholding | [09_thresholding.ipynb](notebooks/09_thresholding.ipynb) | {{deck.ch09_link}} |
| | บทที่ 10 | Kernel และ Convolution | [10_kernels_and_convolution.ipynb](notebooks/10_kernels_and_convolution.ipynb) | {{deck.ch10_link}} |
| | บทที่ 11 | การหาขอบ (Edge Detection) | [11_edges.ipynb](notebooks/11_edges.ipynb) | {{deck.ch11_link}} |
| | บทที่ 12 | Morphology | [12_morphology.ipynb](notebooks/12_morphology.ipynb) | {{deck.ch12_link}} |
| | บทที่ 13 | Contour และการวัดรูปทรง | [13_contours.ipynb](notebooks/13_contours.ipynb) | {{deck.ch13_link}} |
| **[D เทคนิคขั้นสูง](#part-d)** | บทที่ 14 | Hough Transform | [14_hough.ipynb](notebooks/14_hough.ipynb) | {{deck.ch14_link}} |
| | บทที่ 15 | Segmentation ขั้นสูง | [15_advanced_segmentation.ipynb](notebooks/15_advanced_segmentation.ipynb) | {{deck.ch15_link}} |
| | บทที่ 16 | Feature และ Template Matching | [16_features_and_matching.ipynb](notebooks/16_features_and_matching.ipynb) | {{deck.ch16_link}} |
| | บทที่ 17 | จากภาพนิ่งสู่วิดีโอ | [17_video.ipynb](notebooks/17_video.ipynb) | {{deck.ch17_link}} |
| **[E แอปพลิเคชันจริง](#part-e)** | แอป 1 | แยกลูกโป่งหัวใจและนับตามสี | [app1_balloons.ipynb](notebooks/app1_balloons.ipynb) | {{deck.app1_link}} |
| | แอป 2 | เครื่องสแกนเอกสาร | [app2_document_scanner.ipynb](notebooks/app2_document_scanner.ipynb) | {{deck.app2_link}} |
| | แอป 3 | ดึงข้อความไทยจากภาพ | [app3_thai_text.ipynb](notebooks/app3_thai_text.ipynb) | {{deck.app3_link}} |
| | แอป 4 | ตรวจรอยร้าวบนเปลือกไข่ | [app4_cracked_egg.ipynb](notebooks/app4_cracked_egg.ipynb) | {{deck.app4_link}} |
| | แอป 5 | นับลูกบอลเกมแยกตามสี | [app5_bubble_counter.ipynb](notebooks/app5_bubble_counter.ipynb) | {{deck.app5_link}} |
| | แอป 6 | นับนิ้วมือ | [app6_finger_count.ipynb](notebooks/app6_finger_count.ipynb) | {{deck.app6_link}} |
| | แอป 7 | วิเคราะห์ภาพฟุตบอล | [app7_football.ipynb](notebooks/app7_football.ipynb) | {{deck.app7_link}} |
| | แอป 8 | ตรวจเส้นแบ่งเลนบนถนน | [app8_lane_lines.ipynb](notebooks/app8_lane_lines.ipynb) | {{deck.app8_link}} |
| **การบ้าน** | 6 ข้อ | โจทย์ใน [`exercises/`](exercises/) · เฉลยใน [`solutions/`](solutions/) | 6 โจทย์ + 6 เฉลย | {{deck.hw_link}} |

## เส้นทางการเรียนและเมทริกซ์ความเชื่อมโยง

เลือกเรียนได้ 3 แบบตามเป้าหมาย:
- **เรียนตามลำดับ (แนะนำสำหรับคลาส):** สไลด์ชุดที่ 1 (`01`–`08`) → ชุดที่ 2 (`09`–`17`) → ชุดที่ 3 (`app1`–`app8` + การบ้าน 6 ข้อ)
- **เริ่มจากโจทย์การบ้าน:** ทำ [HW 1](exercises/hw1_resize_kernels.ipynb) หลังจบบท 11 · ทำ [HW 2](exercises/hw2_denoise_deblur.ipynb), [HW 4](exercises/hw4_thai_text_extract.ipynb), [HW 5](exercises/hw5_egg_crack.ipynb) หลังจบบท 13 · ทำ [HW 6](exercises/hw6_worksheet_scanner.ipynb) หลังจบบท 14 · ทำ [HW 3](exercises/hw3_balloon_count.ipynb) หลังจบบท 15
- **เริ่มจากแอปพลิเคชัน:** ดูเมทริกซ์ 8×17 ด้านล่างว่าแต่ละแอปในชุดที่ 3 ดึงเทคนิคจากบทที่ 1–17 บทใดบ้าง (`✓` = ใช้ใน pipeline หลัก · `○` = โจทย์ลองทำต่อ · บทที่ 1 เป็นพื้นฐาน array/พิกัดที่ใช้ร่วมกันทุกบท · บทที่ 16–17 เป็น Feature Matching และวิดีโอจึงไม่ได้ใช้ใน 8 แอปภาพนิ่งนี้)

| แอปพลิเคชัน | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | การบ้าน |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **แอป 1** ลูกโป่ง | · | ✓ | ✓ | ✓ | | | ✓ | ✓ | | ○ | | ✓ | ✓ | | ○ | | | [HW 3](exercises/hw3_balloon_count.ipynb) |
| **แอป 2** สแกนเอกสาร | · | ✓ | | ✓ | | ✓ | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | ○ | | | | [HW 6](exercises/hw6_worksheet_scanner.ipynb) |
| **แอป 3** ข้อความไทย | · | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | ○ | | ✓ | ✓ | | | | | [HW 4](exercises/hw4_thai_text_extract.ipynb) |
| **แอป 4** รอยร้าวไข่ | · | ✓ | ○ | ✓ | | | ✓ | ✓ | ✓ | ○ | ✓ | ✓ | ✓ | | | | | [HW 5](exercises/hw5_egg_crack.ipynb) |
| **แอป 5** นับลูกบอลเกม | · | ✓ | ✓ | ✓ | | | ✓ | ✓ | | ✓ | | | | ✓ | ✓ | | | — |
| **แอป 6** นับนิ้วมือ | · | ✓ | | ✓ | | | ✓ | ✓ | ✓ | | | ✓ | ✓ | | ○ | | | — |
| **แอป 7** วิเคราะห์ฟุตบอล | · | ✓ | ✓ | ✓ | | | ✓ | ✓ | | ✓ | | ✓ | ✓ | ✓ | | | | — |
| **แอป 8** เส้นแบ่งเลน | · | ✓ | ✓ | ✓ | ○ | ○ | ✓ | ✓ | ○ | ✓ | ✓ | | | ✓ | | | | — |

### สำหรับผู้สอน: การสร้างเอกสารและสไลด์ซ้ำ

```bash
cd week02
python tools/run_notebooks.py     # รัน notebook ทั้ง 37 ไฟล์ซ้ำ และเทียบตัวเลขกับ results/*.json
python tools/check_theory.py      # ตรวจกติกา "ทฤษฎีมาก่อนโค้ด" ในทุกบทและทุกแอป
python tools/build_slides.py      # สร้างสไลด์ 3 ชุด HTML + slides/deck_manifest.json
python tools/build_readme.py      # รวม readme_parts/ + results/*.json + deck_manifest.json เป็น README.md
```

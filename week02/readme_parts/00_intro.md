# Week 02 — OpenCV จากพิกเซลแรกถึงแอปพลิเคชันจริง

**06048303 การเรียนรู้เชิงลึกสำหรับงานคอมพิวเตอร์วิทัศน์ (DEEP LEARNING FOR COMPUTER VISION)**

ผู้สอน: ผศ. ดร.ทัศนัย พลอยสุวรรณ · [tuchsanai@it.kmitl.ac.th](mailto:tuchsanai@it.kmitl.ac.th)

> **คำถามของบท:** ภาพหนึ่งภาพในคอมพิวเตอร์คือตารางตัวเลข บทนี้ตอบว่าเราต้องทำอะไรกับตัวเลขเหล่านั้น จึงจะแยกวัตถุ วัดขนาด นับจำนวน และตรวจหาความผิดปกติในภาพได้ โดยยังไม่ใช้ deep learning

บทนี้เรียงจากง่ายไปยาก เริ่มจากคำถามว่าภาพคืออะไร แล้วเพิ่มเครื่องมือทีละชิ้น จนต่อเป็นแอปพลิเคชัน 8 ตัวในภาคสุดท้าย ทุกบทใช้ลำดับเดียวกัน: แนวคิด → ฟังก์ชันของ OpenCV → โค้ดตัวอย่าง → ผลการทดลอง → ข้อผิดพลาดที่พบบ่อย → โจทย์ท้ายบท ทฤษฎีของเทคนิคทุกตัวอยู่ก่อนโค้ดที่ใช้เทคนิคนั้นเสมอ

> **สไลด์ประกอบการสอน:** [week02_Slides.html](week02_Slides.html) (278 หน้า · เปิดในเบราว์เซอร์ · ลูกศรเปลี่ยนหน้า · ปุ่ม O เปิดสารบัญ · คลิกภาพเพื่อขยาย)

ตัวเลขผลการทดลองทุกตัวในเอกสารนี้มาจากการรัน notebook จริงด้วย OpenCV 5.1.0 และถูกเติมจากไฟล์ `results/*.json` ตอนสร้างเอกสาร (`python tools/build_readme.py`) ค่าเวลาเป็นค่าของเครื่องที่ใช้รัน เครื่องอื่นจะได้ค่าต่างกัน แต่ลำดับของวิธีที่เร็วและช้ายังเหมือนเดิม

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

- เอกสารนี้ทดสอบกับ OpenCV 5.1.0 ถ้าเครื่องมี OpenCV 4.x โค้ดส่วนใหญ่ยังรันได้ แต่บางจุดต่างกัน เช่น บทที่ 7 ใช้ `cv2.FontFace` ของ OpenCV 5 (มี Pillow เป็นทางสำรอง) และ `cv2.calcHist` ของ OpenCV 5.1 คืน array รูปร่าง `(256,)` แทน `(256, 1)`
- notebook ทุกไฟล์อยู่ใน [notebooks/](notebooks/) และรันได้ทันทีหลัง clone รีโป โดยเปิดจากโฟลเดอร์ `week02/notebooks`
- ภาพที่ใช้ทดลองอยู่ในโฟลเดอร์ [`images/`](../images/) ของรีโป (notebook อ้างด้วย `../../images`) ภาพที่สร้างเพิ่ม 3 ภาพอยู่ใน [images/data/](images/data/)
- notebook แสดงภาพด้วย matplotlib เพราะ `cv2.imshow` ต้องใช้หน้าต่างของระบบปฏิบัติการ และใช้ไม่ได้ใน Jupyter บนเซิร์ฟเวอร์หรือ Google Colab

## แผนที่ของบท

| ภาค | บท | หัวข้อ | Notebook |
|---|---|---|---|
| **A ภาพคืออะไร** | 1 | ภาพดิจิทัลคืออะไร | [01](notebooks/01_what_is_an_image.ipynb) |
| | 2 | อ่าน แสดง และบันทึกภาพ | [02](notebooks/02_read_show_save.ipynb) |
| | 3 | เข้าถึงและแก้ค่าพิกเซล | [03](notebooks/03_pixels_and_arithmetic.ipynb) |
| **B สี รูปทรง และการจัดวาง** | 4 | Grayscale และ Color Space | [04](notebooks/04_color_spaces.ipynb) |
| | 5 | Histogram | [05](notebooks/05_histogram.ipynb) |
| | 6 | การแปลงเชิงเรขาคณิต | [06](notebooks/06_geometric_transforms.ipynb) |
| | 7 | วาดรูปและเขียนข้อความ | [07](notebooks/07_drawing.ipynb) |
| | 8 | Bitwise และ Mask | [08](notebooks/08_bitwise_and_masks.ipynb) |
| **C ฟิลเตอร์และโครงสร้างของภาพ** | 9 | Thresholding | [09](notebooks/09_thresholding.ipynb) |
| | 10 | Kernel และ Convolution | [10](notebooks/10_kernels_and_convolution.ipynb) |
| | 11 | การหาขอบ | [11](notebooks/11_edges.ipynb) |
| | 12 | Morphology | [12](notebooks/12_morphology.ipynb) |
| | 13 | Contour และการวัดรูปทรง | [13](notebooks/13_contours.ipynb) |
| **D เทคนิคขั้นสูง** | 14 | Hough Transform | [14](notebooks/14_hough.ipynb) |
| | 15 | Segmentation ขั้นสูง | [15](notebooks/15_advanced_segmentation.ipynb) |
| | 16 | Feature และ Template Matching | [16](notebooks/16_features_and_matching.ipynb) |
| | 17 | จากภาพนิ่งสู่วิดีโอ | [17](notebooks/17_video.ipynb) |
| **E แอปพลิเคชัน** | แอป 1 | แยกและนับลูกโป่ง | [app1](notebooks/app1_balloons.ipynb) |
| | แอป 2 | เครื่องสแกนเอกสาร | [app2](notebooks/app2_document_scanner.ipynb) |
| | แอป 3 | ดึงข้อความไทยจากภาพ | [app3](notebooks/app3_thai_text.ipynb) |
| | แอป 4 | ตรวจรอยร้าวบนเปลือกไข่ | [app4](notebooks/app4_cracked_egg.ipynb) |
| | แอป 5 | นับลูกบอลในภาพเกมแยกตามสี | [app5](notebooks/app5_bubble_counter.ipynb) |
| | แอป 6 | นับนิ้วมือ | [app6](notebooks/app6_finger_count.ipynb) |
| | แอป 7 | วิเคราะห์ภาพฟุตบอล | [app7](notebooks/app7_football.ipynb) |
| | แอป 8 | ตรวจเส้นแบ่งเลนบนถนน | [app8](notebooks/app8_lane_lines.ipynb) |
| **การบ้าน** | 6 ข้อ | โจทย์ใน [exercises/](exercises/) เฉลยใน [solutions/](solutions/) | |

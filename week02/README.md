# Week 02 — Classical CV ด้วย OpenCV และ machine learning ด้วย scikit-learn

**06048303 การเรียนรู้เชิงลึกสำหรับงานคอมพิวเตอร์วิทัศน์ (DEEP LEARNING FOR COMPUTER VISION)**

ต่อจาก [Week 01](../week01/README.md) · สัปดาห์นี้ลงมือกับภาพจริง: สี การกรอง ขอบ และรูปทรง · แต่ละ LAB เริ่มด้วยวิธีดั้งเดิมที่คนเขียนกฎเอง แล้วแก้โจทย์เดิมด้วย machine learning ของ scikit-learn · ยังไม่ใช้ deep learning และไม่ใช้ GPU

## วิธีเรียนของทุก LAB

| ลำดับ | ทำอะไร | ที่ไหน |
|---|---|---|
| 1 | อ่านทฤษฎี (สมการ ภาพประกอบ sample code) | `01_theory/README.md` ของ LAB |
| 2 | รัน notebook ทฤษฎีใน JupyterLab ของ container แล้วลองเปลี่ยนค่าตามบรรทัด `# ลองเปลี่ยน` | `01_theory/theory.ipynb` |
| 3 | ทำ LAB ทีละขั้นด้วยพรอมต์ Copy & Paste ใน Claude Code | `02_lab/README.md` และ `02_lab/PROMPTS.md` |
| 4 | ทำโจทย์ท้าทายขั้นสุดท้ายโดยเขียนพรอมต์เอง | ท้าย `02_lab/README.md` |

ทุกขั้นของ LAB มี 2 พรอมต์
- **พรอมต์ ก** ให้ AI เขียนไฟล์ `.py` แสดงโค้ดทั้งไฟล์ และอธิบายเป็นตารางว่าแต่ละส่วนทำอะไร ทำไมเลือกวิธีนี้ · ยังไม่รัน · อ่านให้ตอบได้ว่าแต่ละบรรทัดตรงกับทฤษฎีข้อไหน
- **พรอมต์ ข** รันไฟล์นั้นใน container แล้วสรุปผลเป็นตาราง · อ่านผลตามหัวข้อ "อ่านผลอย่างไร"

## LAB ของสัปดาห์นี้

| LAB | เรื่อง | ทฤษฎี | ขั้นที่มีพรอมต์ | โจทย์หลักและผลจากการรันจริง |
|---|---|---|---|---|
| [LAB 1](lab1_color/README.md) | สี: จากช่วง HSV ถึง machine learning | 27 ข้อ | 17 ขั้น + โจทย์ท้าทาย (35 พรอมต์) | แยกลูกโป่งครบ 7 ลูก (IoU 0.92–0.98) · นับลูกบอล 150 ลูกถูกทุกสีบนภาพ 6 สภาพแสง ด้วยโมเดลที่ฝึกจากภาพสังเคราะห์ |
| [LAB 2](lab2_filter/README.md) | การกรองภาพ noise และขอบ | 22 ข้อ | 16 ขั้น + โจทย์ท้าทาย (33 พรอมต์) | กู้ภาพที่เสียหลายแบบจาก 17.7 เป็น 33.6 dB · เรียน kernel จากข้อมูล · ลด noise โดยไม่เคยเห็นภาพสะอาด |
| [LAB 3](lab3_shape/README.md) | threshold ขอบ รูปทรง | 25 ข้อ | 14 ขั้น + โจทย์ท้าทาย (29 พรอมต์) | นับเหรียญที่ติดกัน 23 เหรียญและแยกชนิดได้ครบ · อ่านตัวอักษรด้วย OCR ที่ฝึกเอง · หารอยร้าวแบบ anomaly detection |

ตัวเลขและภาพในหน้า LAB มาจากการรันพรอมต์จริง 1 รอบโดย AI ผู้ช่วยที่ไม่เห็นเฉลย · คำตอบเต็มของ AI ทุกพรอมต์อยู่ที่ `02_lab/results/answers/` และโค้ดที่ AI เขียนอยู่ที่ `02_lab/code_reference/` ของแต่ละ LAB · โค้ดและตัวเลขของผู้เรียนอาจต่างเล็กน้อย เพราะ AI เขียนโค้ดใหม่ทุกครั้ง

## ต้องมีก่อน

- Docker container `deep_vision_5090_vllm` รันอยู่ และ mount โฟลเดอร์ที่มีรีโปนี้ไว้ · ใน container มี OpenCV 5.0 (พร้อม contrib), NumPy, SciPy, matplotlib, scikit-image, scikit-learn และ JupyterLab
- Claude Code เปิดที่โฟลเดอร์รีโป `DL-FOR-COMPUTER-VISION`
- ไม่มีค่าใช้จ่าย และสคริปต์ที่ช้าที่สุดใช้เวลาไม่เกิน 3 นาทีบน CPU
- ถ้ารันจาก Git Bash บน Windows ให้ตั้ง `MSYS_NO_PATHCONV=1` หรือรันจาก PowerShell เพราะ path ใน container จะถูกแปลงผิด

## โครงของแต่ละ LAB

```text
labN_xxx/
  README.md        หน้าดัชนีของ LAB
  01_theory/       README.md (ทฤษฎี) · theory.ipynb · image/ · tools/
  02_lab/          README.md (ขั้นตอนและผลจริง) · PROMPTS.md · code_reference/ · results/ · data/ · challenge/ · tools/
```

เอกสารออกแบบของผู้สอน: [ML_DESIGN.md](ML_DESIGN.md) (เทคนิค machine learning ที่วางไว้รายแลบ และไอเดียของ LAB 4–8)

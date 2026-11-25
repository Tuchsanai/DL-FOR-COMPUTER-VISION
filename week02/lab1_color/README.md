# LAB 1 · สี: จากช่วง HSV ถึง machine learning

**06048303 การเรียนรู้เชิงลึกสำหรับงานคอมพิวเตอร์วิทัศน์** · Week 02 · Classical CV ด้วย OpenCV

คอมพิวเตอร์ไม่เห็น "ลูกโป่ง 7 ลูก" หรือ "ลูกบอล 150 ลูก" มันเห็นตารางตัวเลข · LAB นี้ใช้ **สี** เป็นข้อมูลหลักในการแยกวัตถุและนับจำนวน เริ่มจากช่วง HSV ที่ตั้งด้วยมือ ไปจนถึงแบบจำลองที่เรียนจากข้อมูลด้วย scikit-learn (ยังไม่ใช้ deep learning) และทำโจทย์ 2 ข้อให้จบ

| โจทย์ | ภาพ | เป้าหมาย | จบที่ |
|---|---|---|---|
| ลูกโป่ง | `images/balloon.jpg` | mask ของลูกโป่งทีละลูกครบ 7 ลูก IoU ทุกลูกไม่ต่ำกว่า 0.90 | ขั้นที่ 7 (IoU 0.9215–0.9821) |
| ลูกบอล | `images/game0.jpg` และภาพที่แสงเปลี่ยน | นับได้ 150 ลูกและถูกทุกสี | ขั้นที่ 4 (ภาพเดิม) · ขั้นที่ 9 (แสงเปลี่ยน 4 แบบ) · ขั้นที่ 11 (ทั้ง 6 ภาพรวมไฟ 2 ดวงคนละสี ด้วยโมเดลที่ฝึกจากภาพสังเคราะห์) |

## ลำดับการเรียน

| ลำดับ | ทำอะไร | อยู่ที่ |
|---|---|---|
| 1 | อ่านทฤษฎีของสี 27 ข้อ แต่ละข้อมีสมการ ตัวเลขจริง ภาพ และ sample code | [01_theory/README.md](01_theory/README.md) |
| 2 | รัน notebook ทฤษฎีใน JupyterLab ของ container แล้วลองเปลี่ยนค่าตามบรรทัด `# ลองเปลี่ยน` | [01_theory/theory.ipynb](01_theory/theory.ipynb) |
| 3 | ทำ LAB 18 ขั้นด้วยการวางพรอมต์ทีละตัวใน Claude Code แล้วอ่านโค้ดและผลเทียบกับทฤษฎี | [02_lab/README.md](02_lab/README.md) · [02_lab/PROMPTS.md](02_lab/PROMPTS.md) |

| ส่วนของ LAB | ขั้น | เนื้อหา |
|---|---|---|
| A · พื้นฐานของสี | 1–4 | ภาพเป็นตัวเลข · HSV, Lab, histogram, mask · erosion และ connected components · distance transform |
| B · machine learning กับสี | 5–10 | k-means กับ Gaussian mixture · ตัวจำแนกจากเส้นที่ลากกำกับ, Gaussian process และ active learning · watershed แยกลูกโป่ง · Gaussian process ประมาณสนามแสง · von Mises mixture · ปรับเทียบสีด้วย regression |
| C · ฝึกโมเดลเอง | 11–14 | ฝึกตัวจำแนกด้วยภาพสังเคราะห์แล้วทดสอบกับภาพจริง (domain randomisation) · ablation, learning curve และ feature importance · ตัวแทนสีที่ไม่เปลี่ยนตามแสงด้วย log-chromaticity, PCA และ LDA · ต้นไม้ตัดสินใจ, ensemble และ gradient boosting |
| D · เทคนิคเพิ่มเติม | 15–17 | conformal prediction · เลือกแกนสีด้วย AUC บนแผ่นจุดที่ตัวเลขหายไปในภาพเทา · anomaly detection หาเม็ดผิดสี |
| โจทย์ท้าทาย | 18 | ไฟ 2 ดวงคนละสี ผู้เรียนเขียนพรอมต์เอง |

## ต้องมีก่อน

- Docker container `deep_vision_5090_vllm` รันอยู่ และ mount โฟลเดอร์ที่มีรีโปนี้ไว้ (ใน container มี OpenCV 5.0, NumPy, SciPy, matplotlib, scikit-image, scikit-learn และ JupyterLab)
- Claude Code เปิดที่โฟลเดอร์รีโป `DL-FOR-COMPUTER-VISION` · พรอมต์ทุกตัวทำงานที่โฟลเดอร์ `week02/lab1_color/02_lab`
- LAB นี้ไม่ใช้ GPU ไม่ใช้ deep learning (machine learning ทั้งหมดใช้ scikit-learn) และไม่มีค่าใช้จ่าย

## โฟลเดอร์

| โฟลเดอร์ | คืออะไร |
|---|---|
| [01_theory](01_theory) | บทเรียนทฤษฎี (`README.md`) · notebook (`theory.ipynb`) · ภาพประกอบ (`image/`) · สคริปต์ที่สร้างภาพและ notebook (`tools/`) |
| [02_lab](02_lab) | บทเรียนภาคปฏิบัติ (`README.md`) · พรอมต์ (`PROMPTS.md`) · ข้อมูล (`data/`, `challenge/`) · โค้ดที่ AI เขียนในการรันพรอมต์จริง (`code_reference/`) · ผลจริงและคำตอบของ AI (`results/`, `results/answers/`) · สคริปต์ของผู้สอน (`tools/`) |

ตัวเลขและภาพในบทเรียนภาคปฏิบัติมาจากการรันพรอมต์ตามตัวอักษร 1 รอบโดยผู้ช่วย AI · ตัวเลขของผู้เรียนอาจต่างได้ในจุดที่พรอมต์ปล่อยให้ AI เลือกรายละเอียดเอง

LAB ถัดไป: [LAB 2 · การกรองภาพ noise และขอบ](../lab2_filter/README.md)

#!/usr/bin/env python3
"""สร้างสไลด์ week02_Slides.html (OpenCV จากพิกเซลแรกถึงแอปพลิเคชันจริง)

  cd week02 && python tools/build_slides.py

ที่มาของเนื้อหา
- โครงสไลด์ของแต่ละบทและแต่ละแอปพลิเคชัน: slides/<prefix>.json (เรียบเรียงจาก readme_parts/<prefix>.md · 1 สไลด์ 1 ประเด็น)
- ตัวเลขผลการทดลอง: เขียนเป็น {{prefix.key}} ใน JSON แล้วเติมจาก results/<prefix>.json ตอนสร้าง (ไม่มีตัวเลขที่พิมพ์ด้วยมือ)
- ภาพผลการทดลอง: images/results/ (ภาพจาก notebook ที่รันจริง) · ภาพอธิบายแนวคิดและภาพหน้าคั่น: images/slides/ (สร้างด้วย AI)
- ตารางแผนที่ของบท ตารางการบ้าน และตารางเลือกเทคนิค: อ่านจาก README.md ตอนสร้าง
- เครื่องมือเรนเดอร์: tools/slides_engine.py (คัดลอกจากสกิล readme-slides ไม่แก้)
ลำดับในแต่ละบท: คำถามของบท → แนวคิดและกลไก → ฟังก์ชันของ OpenCV → โค้ด → ผลจริง → ข้อผิดพลาด → โจทย์ (ทฤษฎีมาก่อนโค้ดเสมอ)
"""
import glob, io, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slides_engine as E
from slides_engine import CTX, add, note, fig, explain, tiles, versus, tbl, code, table, md

S = E.slide
ROOT = E.ROOT
OUT, TITLE = "week02_Slides.html", "Week 02 · OpenCV จากพิกเซลแรกถึงแอปพลิเคชันจริง"
SIM = "ภาพจำลอง"
WIDE = 1.9                       # ภาพที่กว้างต่อสูงเกินค่านี้ใช้การจัดวางแบบภาพบน ขั้นตอนล่าง
E.CSS += """
.wsteps{display:grid;grid-template-columns:repeat(var(--cols,3),1fr);gap:0 1.5em;align-items:start}
.wsteps .stp{border-top:2px solid var(--line);padding:.5em 0 0;line-height:1.4}
"""
RES = {os.path.basename(p)[:-5]: json.load(io.open(p, encoding="utf-8")) for p in glob.glob(os.path.join(ROOT, "results", "*.json"))}
PH = re.compile(r"\{\{\s*([a-z0-9]+)\.([A-Za-z0-9_]+)\s*(?::([^}]+?))?\s*\}\}")

PARTS = [
    ("A", "ภาพคืออะไร", [1, 2, 3], "s01-partA.jpg", "ภาพคือ array ของตัวเลข การนำภาพเข้าและออกจากโปรแกรม และการแก้ค่าพิกเซลโดยตรง"),
    ("B", "สี รูปทรง และการจัดวาง", [4, 5, 6, 7, 8], "s02-partB.jpg", "เปลี่ยนวิธีแทนสี ดูการกระจายของความสว่าง ย้ายและบิดตำแหน่งพิกเซล วาดผลลัพธ์ และเลือกบางส่วนของภาพด้วย mask"),
    ("C", "ฟิลเตอร์และโครงสร้างของภาพ", [9, 10, 11, 12, 13], "s03-partC.jpg", "threshold → convolution → ขอบ → morphology → contour ซึ่งเป็นแกนของแอปพลิเคชันเกือบทุกตัว"),
    ("D", "เทคนิคขั้นสูง", [14, 15, 16, 17], "s04-partD.jpg", "หาเส้นและวงกลม แยกวัตถุที่ติดกัน จับคู่จุดระหว่างสองภาพ และขยายจากภาพนิ่งไปเป็นวิดีโอ"),
]


def fill(text):
    """เติม {{prefix.key[:fmt]}} จาก results/*.json · key ที่ไม่มีอยู่จริงทำให้การสร้างหยุด"""
    def rep(m):
        pre, key, fmt = m.group(1), m.group(2), m.group(3)
        if pre not in RES or key not in RES[pre]:
            raise SystemExit("สไลด์อ้างตัวเลขที่ไม่มีใน results: %s.%s" % (pre, key))
        v = RES[pre][key]
        if fmt:
            return format(int(v) if fmt.endswith("d") else float(v), fmt)
        return ("%.4f" % v).rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
    return PH.sub(rep, text)


def deep(x):
    if isinstance(x, str):
        return fill(x)
    if isinstance(x, list):
        return [deep(i) for i in x]
    if isinstance(x, dict):
        return {k: deep(v) for k, v in x.items()}
    return x


def img_path(prefix, name):
    if name == "NEW":
        return "images/slides/n-%s.jpg" % prefix
    for ext in (".jpg", ".png"):
        if os.path.exists(os.path.join(ROOT, "images", "results", name + ext)):
            return "images/results/" + name + ext
    raise SystemExit("สไลด์ของ %s อ้างภาพที่ไม่มี: %s" % (prefix, name))


def recolor(src):
    return re.sub(r"\\textcolor\{([a-z]+)\}", lambda m: r"\textcolor{%s}" % E.PALETTE.get(m.group(1), m.group(1)), src)


def steps_only(title, items):
    """สไลด์รายการเรียงเลข ไม่มีภาพ (โจทย์ท้ายบท และข้อสรุป)"""
    side = "".join('<div class="stp"><span class="n">%d</span><span>%s</span></div>' % (k + 1, md(x)) for k, x in enumerate(items))
    return S(title, '<div class="ex"><div class="side fitbox">%s</div></div>' % side)


def render(prefix, s):
    """สไลด์ 1 ใบจากรายการใน slides/<prefix>.json"""
    t, title = s["type"], s["title"]
    post = note(s["post"]) if s.get("post") else ""
    if t == "question":
        return S(title, '<p class="bigq">%s</p>' % md(s["text"]), cls="mid")
    if t == "explain":
        src = img_path(prefix, s["img"])
        w, h = E.img_size(src)
        if os.path.exists(os.path.join(ROOT, src)) and w / h >= WIDE:
            # ภาพแนวกว้าง (หลายช่องเรียงกัน): ภาพเต็มความกว้างด้านบน ขั้นตอนเรียงเป็นคอลัมน์ด้านล่าง เพื่อให้ภาพใหญ่พออ่าน
            steps = "".join('<div class="stp"><span class="n">%d</span><span>%s</span></div>' % (k + 1, md(x)) for k, x in enumerate(s["steps"]))
            body = '<div class="fig" style="--figmin:300px">%s</div><div class="wsteps" style="--cols:%d">%s</div>%s' % (
                E.img_tag({"src": src, "alt": E.plain(title)}), len(s["steps"]), steps, post)
            return S(title, body, maxfs=1.2)
        sl = explain(title, src, s["steps"], post)
        if s["img"] == "NEW" and os.path.exists(os.path.join(ROOT, src)):
            sl["tag"] = SIM
        return sl
    if t == "fig":
        return fig(title, img_path(prefix, s["img"]), s.get("cap", ""))
    if t == "equation":
        srcs = [recolor(x) for x in s["tex"]]
        return E.equation(title, srcs if len(srcs) > 1 else srcs[0], [tuple(p) for p in s.get("parts", [])], lead=s.get("lead", ""), post=post)
    if t == "code":
        return code(title, s["code"], "python", post=note(s["post"], label="ผลที่ได้") if s.get("post") else "")
    if t == "versus":
        lab = lambda d: (md(d[0]),) + tuple(d[1:])        # ป้ายหัวการ์ดเขียน `โค้ด` ได้
        return S(title, versus(s.get("call", ""), lab(s["bad"]), lab(s["good"])) + post, cls="mid")
    if t == "tiles":
        return S(title, tiles([tuple((list(i) + ["", ""])[:4]) for i in s["items"]]) + post, cls="mid")
    if t == "table":
        return tbl(title, {"t": "table", "head": s["head"], "rows": s["rows"]}, post=post)
    if t == "exercise":
        return steps_only(title, s["items"])
    raise SystemExit("ไม่รู้จักชนิดสไลด์ %r ใน %s" % (t, prefix))


def unit(prefix):
    p = os.path.join(ROOT, "slides", prefix + ".json")
    if not os.path.exists(p):
        if os.environ.get("SLIDES_DRAFT"):          # ระหว่างทำ: ข้ามหน่วยที่ยังไม่มีโครงสไลด์
            print("ข้าม (ยังไม่มีโครงสไลด์):", prefix)
            return
        raise SystemExit("ไม่พบโครงสไลด์ " + p)
    for s in deep(json.load(io.open(p, encoding="utf-8"))):
        add(render(prefix, s))


def heading(prefix_text):
    """ชื่อเต็มของหัวข้อ README ที่ขึ้นต้นด้วย prefix_text"""
    for s in E.SECS:
        if s["text"].startswith(prefix_text):
            return s["text"]
    raise KeyError(prefix_text)


def build():
    E.load("README.md", latex=True)
    img = "images/slides/"

    # ===== เปิด: ปก → คำถามของบท → แผนที่ของบท → การเตรียมเครื่อง
    CTX.update(kicker="", group="เริ่มต้น")
    add(E.cover("OpenCV จากพิกเซลแรกถึงแอปพลิเคชันจริง", "ภาพคือตารางตัวเลข บทนี้สอนว่าต้องทำอะไรกับตัวเลขเหล่านั้น",
                img + "s00-cover.jpg", small="Week 02 · 06048303 Deep Learning for Computer Vision"))
    CTX["kicker"] = "ภาพรวมของบท"
    add(S("บทนี้ตอบว่าต้องทำอะไรกับตารางตัวเลข จึงจะแยก วัด และนับวัตถุได้", '<p class="bigq">ภาพหนึ่งภาพในคอมพิวเตอร์คือตารางตัวเลข เราต้องทำอะไรกับตัวเลขเหล่านั้น '
          'จึงจะแยกวัตถุ วัดขนาด นับจำนวน และตรวจหาความผิดปกติได้ โดยยังไม่ใช้ deep learning</p>', cls="mid"))
    plan = {"t": "table", "head": ["ภาค", "บท", "เรียนอะไร"],
            "rows": [["**%s** %s" % (a, n), "%d–%d" % (ch[0], ch[-1]), d] for a, n, ch, _, d in PARTS]
            + [["**E** แอปพลิเคชัน", "แอป 1–8", "ต่อเทคนิคของบทที่ 1–17 เป็น pipeline แก้โจทย์จริง และดูว่าล้มเหลวเมื่อใด"]]}
    add(tbl("บทนี้เรียงจากง่ายไปยาก 5 ภาค 17 บท และ 8 แอปพลิเคชัน", plan,
            post=note("ทุกบทใช้ลำดับเดียวกัน: แนวคิด → ฟังก์ชันของ OpenCV → โค้ด → ผลการทดลองจริง → ข้อผิดพลาดที่พบบ่อย → โจทย์", label="ลำดับ"), tag="แผนที่ของบท"))
    add(code("ติดตั้ง OpenCV 5.1 ขึ้นไป และแสดงภาพใน notebook ด้วย matplotlib", E.codes("การเตรียมเครื่อง")[0]["text"] + "\n\n" + E.codes("การเตรียมเครื่อง")[1]["text"], "python",
             post=note("notebook แสดงภาพด้วย matplotlib เพราะ `cv2.imshow` ต้องใช้หน้าต่างของระบบปฏิบัติการ จึงใช้ไม่ได้ใน Jupyter บนเซิร์ฟเวอร์", label="หมายเหตุ")))

    # ===== ภาค A–D: หน้าคั่น แล้วเล่าทีละบท
    for letter, name, chapters, bg, desc in PARTS:
        CTX.update(kicker="", group="ภาค %s · %s" % (letter, name))
        add(E.divider("ภาค %s" % letter, name, "<p>บทที่ %d–%d · %s</p>" % (chapters[0], chapters[-1], desc), img + bg))
        for n in chapters:
            full = heading("บทที่ %d " % n)                       # "บทที่ 10 — Kernel และ Convolution"
            short = full.split("—", 1)[1].strip()
            CTX.update(kicker="ภาค %s · บทที่ %d · %s" % (letter, n, short), group="บทที่ %d · %s" % (n, short))
            unit("ch%02d" % n)

    # ===== ภาค E: แอปพลิเคชัน
    CTX.update(kicker="", group="ภาค E · แอปพลิเคชัน")
    add(E.divider("ภาค E", "แอปพลิเคชัน: ต่อเทคนิคเป็น pipeline",
                  "<p>8 โจทย์ เรียงจากง่ายไปยาก · ทุกโจทย์ใช้เฉพาะเทคนิคของบทที่ 1–17 และแสดงกรณีที่วิธีนี้ล้มเหลว</p>", img + "s05-partE.jpg"))
    for k in range(1, 9):
        full = heading("แอปพลิเคชัน %d " % k)
        short = full.split("—", 1)[1].strip()
        CTX.update(kicker="ภาค E · แอปพลิเคชัน %d · %s" % (k, short), group="แอป %d · %s" % (k, short))
        unit("app%d" % k)

    # ===== การบ้านและปิดบท
    CTX.update(kicker="การบ้าน", group="การบ้านและปิดบท")
    add(tbl("การบ้าน 6 ข้อ: โจทย์อยู่ใน exercises เฉลยอยู่ใน solutions", table("ภาพรวมของการบ้าน", "ข้อ"),
            post=note("ทุกข้อใช้เฉพาะเทคนิคของบทที่ 1–17 และบอกบทที่ต้องอ่านก่อนทำ", label="กติกา")))
    CTX["kicker"] = "ปิดบท"
    add(tbl("เลือกเทคนิคจากลักษณะของโจทย์ ไม่ใช่จากความคุ้นเคย", table("เลือกเทคนิคตามโจทย์", "ถ้าโจทย์")))
    add(steps_only("ข้อจำกัดของวิธีที่ตั้งค่าด้วยมือ คือเหตุผลของสัปดาห์ถัดไป", [x for x in E.sec("ข้อจำกัดของ classical computer vision") if x["t"] == "ul"][0]["items"][:4]))
    CTX.update(kicker="", group="การบ้านและปิดบท")
    add(E.divider("จบบท", "ถัดไป: ให้เครื่องเรียนค่าเหล่านี้เอง",
                  '<p>รายละเอียดเต็ม โค้ด และผลการทดลองทุกตัว: <a href="README.md" target="_blank">README.md</a> · '
                  'notebook 25 ไฟล์ใน <a href="notebooks/" target="_blank">notebooks/</a></p>', img + "s06-closing.jpg"))
    return E.SL


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    E.write(build(), out=OUT, title=TITLE)

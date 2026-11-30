#!/usr/bin/env python3
"""รัน notebook ของบทซ้ำทั้งหมด (หรือเฉพาะที่ระบุ) แล้วรายงานผล และเทียบตัวเลขใน results/*.json ก่อนกับหลังรัน

  python tools/run_notebooks.py                 รันทุกไฟล์ใน notebooks/ exercises/ solutions/
  python tools/run_notebooks.py 14_ app3 hw2    รันเฉพาะไฟล์ที่ชื่อมีคำเหล่านี้

ใช้ยืนยันว่า notebook ทุกไฟล์รันได้จริงบนเครื่องนี้ และตัวเลขที่ผู้เขียนรายงานตรงกับที่รันได้
ค่าที่เป็นเวลา (key ลงท้าย _ms, _s, _sec หรือมีคำว่า time, speed, fps) ต่างกันได้ตามเครื่อง จึงแยกรายงาน
"""
import errno
import glob, io, json, os, re, subprocess, sys, time
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEKEY = re.compile(r"^ms_|_vs_|(_ms|_s|_sec|_us)$|time|speed|fps|ratio_slower|times_slower|slowdown|x_slower", re.I)


def load_results():
    return {os.path.basename(p)[:-5]: json.load(io.open(p, encoding="utf-8")) for p in glob.glob(os.path.join(ROOT, "results", "*.json"))}


def compact(path, quality=82):
    """ลดขนาดไฟล์ notebook: ภาพ PNG ที่ฝังในผลลัพธ์ถูกแปลงเป็น JPEG (รีโปไม่ต้องเก็บไฟล์ละหลาย MB)
    ภาพผลการทดลองฉบับเต็มยังอยู่ใน images/results/*.png"""
    import base64
    from PIL import Image
    nb = json.load(io.open(path, encoding="utf-8"))
    changed = False
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            d = o.get("data", {})
            if "image/png" in d:
                raw = base64.b64decode(d["image/png"] if isinstance(d["image/png"], str) else "".join(d["image/png"]))
                im = Image.open(io.BytesIO(raw))
                if im.mode in ("RGBA", "LA", "P"):
                    bg = Image.new("RGB", im.size, "white")
                    im = im.convert("RGBA")
                    bg.paste(im, mask=im.split()[3])
                    im = bg
                buf = io.BytesIO()
                im.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
                if buf.tell() < len(raw):
                    del d["image/png"]
                    d["image/jpeg"] = base64.b64encode(buf.getvalue()).decode("ascii")
                    changed = True
    if changed:
        io.open(path, "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


def execute_notebook(path):
    # nbconvert overwrites --inplace even if the mount fails mid-write.
    # Stage its output beside the original and replace only after success.
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as output:
                run = subprocess.run(
                    [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                     "--output-dir", output, "--output", path.name, path.name,
                     "--ExecutePreprocessor.timeout=900"],
                    cwd=path.parent, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if run.returncode == 0:
                    result = Path(output) / path.name
                    result.chmod(path.stat().st_mode)
                    result.replace(path)
                    return None
                error = run.stderr or run.stdout or f"nbconvert exit {run.returncode}"
                plain = re.sub(r"\x1b\[[0-9;]*m", "", error)
                transient = re.search(r"(?:OSError|IOError):\s*\[Errno 22\]", plain) is not None
        except OSError as exc:
            error = str(exc)
            transient = exc.errno == errno.EINVAL
        if not transient or attempt == 2:
            return error
        print(f"ลองซ้ำ {attempt + 1}/2 ใน 3 วินาที · {path.name} · [Errno 22]", flush=True)
        time.sleep(3)


def main():
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    pats = sys.argv[1:]
    nbs = []
    for d in ("notebooks", "exercises", "solutions"):
        nbs += sorted(glob.glob(os.path.join(ROOT, d, "*.ipynb")))
    if pats:
        nbs = [n for n in nbs if any(p in os.path.basename(n) for p in pats)]
    before = load_results()
    fails = []
    for nb in nbs:
        t0 = time.time()
        error = execute_notebook(Path(nb))
        ok = error is None
        print("%s %-46s %5.0f s" % ("OK  " if ok else "FAIL", os.path.relpath(nb, ROOT), time.time() - t0), flush=True)
        if not ok:
            fails.append(nb)
            print("     " + "\n     ".join(error.strip().splitlines()[-2:]))
    after = load_results()
    diff_num, diff_time, same = [], [], 0
    for pre in sorted(after):
        for k, v in after[pre].items():
            old = before.get(pre, {}).get(k, "<ไม่มี>")
            if old == v:
                same += 1
            elif TIMEKEY.search(k):
                diff_time.append((pre, k, old, v))
            else:
                diff_num.append((pre, k, old, v))
    print("\nรัน %d ไฟล์ · ล้ม %d · ตัวเลขตรงกับก่อนรัน %d ค่า · เวลาต่าง %d ค่า · ตัวเลขอื่นต่าง %d ค่า" % (len(nbs), len(fails), same, len(diff_time), len(diff_num)))
    for pre, k, old, v in diff_num:
        print("  ต่าง: %s.%s  ก่อน=%r  หลัง=%r" % (pre, k, old, v))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

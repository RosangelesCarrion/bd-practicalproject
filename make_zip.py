"""Builds the ZIP for Moodle with only the elements required by the statement.

Usage: python make_zip.py
"""
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["notebook.ipynb", "app.py", "report.pdf", "requirements.txt"]
FOLDERS = ["best_model"]

missing = [f for f in FILES + FOLDERS if not (HERE / f).exists()]
if missing:
    sys.exit(f"Missing before zipping: {missing}  (export the report from Word as report.pdf)")

out = HERE / "entrega_spark_practical_work.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(HERE / f, f)
    for folder in FOLDERS:
        for p in sorted((HERE / folder).rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(HERE).as_posix())
print(f"Created {out.name}:")
for name in sorted({n.split('/')[0] for n in zipfile.ZipFile(out).namelist()}):
    print("  ", name)

"""Download the AI4I 2020 dataset from the UCI repository into data/raw/.

Run from the repo root:  python src/download_data.py
If this fails (no internet, site changed), download the CSV by hand from
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
and save it as data/raw/ai4i2020.csv
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"

OUT.parent.mkdir(parents=True, exist_ok=True)
print("Downloading", URL)
with urllib.request.urlopen(URL, timeout=60) as resp:
    data = resp.read()
with zipfile.ZipFile(io.BytesIO(data)) as z:
    csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
    if not csv_names:
        raise SystemExit(f"No CSV found in the zip. Files: {z.namelist()}")
    OUT.write_bytes(z.read(csv_names[0]))
print("Saved", OUT)

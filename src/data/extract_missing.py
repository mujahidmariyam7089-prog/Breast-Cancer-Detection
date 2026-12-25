import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cbis-ddsm"
ZIP = DATA / "cbis-ddsm-breast-cancer-image-dataset.zip"

with zipfile.ZipFile(ZIP) as z:
    members = [m for m in z.infolist() if not m.is_dir()]
    missing = [m for m in members if not (DATA / m.filename).exists()]
    print(f"Files in zip: {len(members)}")
    print(f"Missing on disk: {len(missing)}")
    if members:
        print(f"Example entry name: {members[0].filename}")

    failed = []
    for i, m in enumerate(missing, 1):
        try:
            z.extract(m, DATA)
        except Exception as e:
            failed.append((m.filename, str(e)))
        if i % 500 == 0:
            print(f"  extracted {i}/{len(missing)}")

print(f"\nDone. Failed: {len(failed)}")
for name, err in failed[:5]:
    print(f"  {name}: {err}")

n_jpg = sum(1 for _ in (DATA / "jpeg").rglob("*.jpg"))
print(f"JPEG files now on disk: {n_jpg}")

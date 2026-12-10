"""Print what is inside the unzipped RxHandBD folders. Read-only."""
import collections
from pathlib import Path
from PIL import Image

for root in ("RxHandBD", "RxHand Original"):
    r = Path(root)
    print("=" * 70, f"\n{root}", "(missing)" if not r.exists() else "")
    if not r.exists():
        continue
    folders = collections.defaultdict(list)
    for p in r.rglob("*"):
        if p.is_file():
            folders[str(p.parent.relative_to(r))].append(p)
    for folder, files in sorted(folders.items()):
        exts = collections.Counter(f.suffix.lower() for f in files)
        print(f"\n[{folder or '.'}]  {len(files)} files  {dict(exts)}")
        print("  e.g.", ", ".join(f.name for f in sorted(files)[:3]))
        imgs = [f for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png")][:5]
        if imgs:
            print("  sizes (w x h):", [Image.open(f).size for f in imgs])
        for f in files:
            if f.suffix.lower() == ".csv":
                print(f"  --- first 5 lines of {f.name} ---")
                with open(f, encoding="utf-8", errors="replace") as fh:
                    for _, line in zip(range(5), fh):
                        print("  ", line.rstrip())

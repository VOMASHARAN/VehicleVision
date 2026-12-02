from pathlib import Path
import cv2
import numpy as np

root = Path("/mnt/c/Users/shara/Downloads")
output = Path("outputs/video_contact_sheet.jpg")
output.parent.mkdir(parents=True, exist_ok=True)

extensions = {".mp4", ".mov", ".avi", ".mkv"}
files = sorted(
    p for p in root.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)

records = []
tiles = []

print("\n===== VIDEO INVENTORY =====")

for path in files:
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        cap.release()
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = count / fps if fps > 0 else 0

    if count <= 0 or width <= 0 or height <= 0:
        cap.release()
        continue

    sample_time = min(1.0, duration * 0.25)
    cap.set(cv2.CAP_PROP_POS_MSEC, sample_time * 1000)
    ok, frame = cap.read()

    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()

    cap.release()

    if not ok:
        continue

    index = len(records) + 1
    records.append(path)

    thumb = cv2.resize(frame, (320, 180))
    cv2.rectangle(thumb, (0, 0), (320, 45), (0, 0, 0), -1)

    name = path.name[:38]
    cv2.putText(
        thumb, f"#{index} {name}",
        (7, 20), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (255, 255, 255), 1
    )
    cv2.putText(
        thumb, f"{width}x{height} | {duration:.1f}s",
        (7, 40), cv2.FONT_HERSHEY_SIMPLEX,
        0.43, (255, 255, 255), 1
    )

    tiles.append(thumb)

    print(
        f"{index:02d}. {path.name} | "
        f"{width}x{height} | {duration:.1f}s | "
        f"{path}"
    )

if not tiles:
    raise SystemExit("No readable videos found.")

columns = 4
rows = (len(tiles) + columns - 1) // columns
sheet = np.zeros((rows * 195, columns * 320, 3), dtype=np.uint8)

for i, tile in enumerate(tiles):
    y = (i // columns) * 195
    x = (i % columns) * 320
    sheet[y:y+180, x:x+320] = tile

cv2.imwrite(str(output), sheet)

with open("outputs/video_inventory.txt", "w") as f:
    for i, path in enumerate(records, 1):
        f.write(f"{i}. {path}\n")

print(f"\nTotal readable videos: {len(records)}")
print(f"Contact sheet: {output}")

import csv
from collections import defaultdict, Counter

path = "outputs/full_video_tracking/tracking_results.csv"

tracks = defaultdict(list)

with open(path, newline="") as file:
    for row in csv.DictReader(file):
        tracks[row["track_id"]].append(row)

durations = []

print("\n===== TRACK QUALITY ANALYSIS =====")

for track_id, rows in tracks.items():
    rows.sort(key=lambda r: float(r["timestamp_s"]))

    start = float(rows[0]["timestamp_s"])
    end = float(rows[-1]["timestamp_s"])

    duration = end - start + 1/30

    durations.append(duration)

classes = Counter(
    rows[0]["class_name"] for rows in tracks.values()
)

print("Unique tracks:", len(tracks))
print("Class distribution:", dict(classes))

print("\n===== TRACK DURATION DISTRIBUTION =====")

for label, minimum, maximum in [
    ("Under 0.5 sec", 0, 0.5),
    ("0.5 - 1 sec", 0.5, 1),
    ("1 - 2 sec", 1, 2),
    ("2 - 5 sec", 2, 5),
    ("Above 5 sec", 5, float("inf"))
]:
    count = sum(
        minimum <= duration < maximum
        for duration in durations
    )
    print(f"{label}: {count}")

print("\n===== LONGEST TRACKS =====")

ranked = sorted(
    (
        (len(rows), track_id,
         rows[0]["class_name"],
         float(rows[-1]["timestamp_s"]) -
         float(rows[0]["timestamp_s"]))
        for track_id, rows in tracks.items()
    ),
    reverse=True
)

for frames, track_id, vehicle, duration in ranked[:15]:
    print(
        f"ID {track_id}: {vehicle} | "
        f"{frames} records | {duration:.2f}s"
    )

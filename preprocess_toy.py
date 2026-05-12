from pathlib import Path
import cv2
import pandas as pd

RAW_DIR = Path(r"E:\VC\toy\raw")
OUT_ROOT = Path(r"E:\VC\toy\frames")
DF_ROOT = Path(r"E:\VC\toy\features")

OUT_ROOT.mkdir(parents=True, exist_ok=True)
DF_ROOT.mkdir(parents=True, exist_ok=True)

PHASE_TO_ID = {
    "Preparation": 0,
    "CalotTriangleDissection": 1,
    "ClippingCutting": 2,
    "GallbladderDissection": 3,
    "GallbladderPackaging": 4,
    "CleaningCoagulation": 5,
    "GallbladderRetraction": 6,
}

VIDEO_IDS = ["01", "05", "08", "10"]


def extract_frames(video_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"{video_path.name}: fps={fps}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out_path = out_dir / f"{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        frame_idx += 1

    cap.release()
    print(f"Saved {frame_idx} frames to {out_dir}")


rows = []

for vid in VIDEO_IDS:
    video_file = RAW_DIR / f"video{vid}.mp4"
    phase_file = RAW_DIR / f"video{vid}-phase.txt"
    frame_dir = OUT_ROOT / f"video_{vid}"

    if not video_file.exists():
        print(f"Missing video: {video_file}")
        continue
    if not phase_file.exists():
        print(f"Missing phase file: {phase_file}")
        continue

    extract_frames(video_file, frame_dir)

    ann = pd.read_csv(phase_file, sep=r"\s+", engine="python")
    ann.columns = ["Frame", "Phase"]

    for _, r in ann.iterrows():
        frame_idx = int(r["Frame"])
        phase_name = str(r["Phase"]).strip()

        if phase_name not in PHASE_TO_ID:
            print(f"Unknown phase '{phase_name}' in {phase_file.name}, skipping")
            continue

        img_name = f"{frame_idx:06d}.jpg"
        img_path = frame_dir / img_name

        if not img_path.exists():
            print(f"Missing extracted frame: {img_path}")
            continue

        rows.append({
            "image_path": f"video_{vid}/{img_name}",
            "class": PHASE_TO_ID[phase_name],
            "video_idx": int(vid),
            "tool_Grasper": 0,
            "tool_Bipolar": 0,
            "tool_Hook": 0,
            "tool_Scissors": 0,
            "tool_Clipper": 0,
            "tool_Irrigator": 0,
            "tool_SpecimenBag": 0,
        })

df = pd.DataFrame(rows)
out_pkl = DF_ROOT / "cholec_split_250px_25fps.pkl"
df.to_pickle(out_pkl)

print("\nDone.")
print(f"Saved dataframe: {out_pkl}")
print(f"Total rows: {len(df)}")

if not df.empty:
    print("\nClass counts:")
    print(df["class"].value_counts().sort_index())
    print("\nSample rows:")
    print(df.head())
else:
    print("\nDataframe is empty. Check phase names and file paths.")
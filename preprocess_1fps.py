from pathlib import Path
import cv2
import pandas as pd

# =========================
# PATHS
# =========================

# Change this to whichever video folder you want to use
# Example:
# VIDEO_DIR = Path(r"E:\VC\cholec80\videos")
# or
# VIDEO_DIR = Path(r"E:\VC\cholec80\videos_CRF13")
VIDEO_DIR = Path(r"E:\VC\cholec80\videos")

# Phase annotations are in a separate folder
PHASE_DIR = Path(r"E:\VC\cholec80\phase_annotations")

# Outputs
OUT_ROOT = Path(r"E:\VC\cholec80_processed_1fps\videos\frames")
DF_ROOT = Path(r"E:\VC\cholec80_processed_1fps\videos\dataframes")

OUT_ROOT.mkdir(parents=True, exist_ok=True)
DF_ROOT.mkdir(parents=True, exist_ok=True)

# =========================
# PHASE LABEL MAP
# =========================

PHASE_TO_ID = {
    "Preparation": 0,
    "CalotTriangleDissection": 1,
    "ClippingCutting": 2,
    "GallbladderDissection": 3,
    "GallbladderPackaging": 4,
    "CleaningCoagulation": 5,
    "GallbladderRetraction": 6,
}

# =========================
# FRAME EXTRACTION AT 1 FPS
# =========================

def extract_frames_1fps(video_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS for video: {video_path}")

    frame_interval = max(1, int(round(fps)))  # 25 fps -> keep every 25th frame = 1 fps

    print(f"{video_path.name}: original fps={fps}, extracting at 1 fps")

    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            out_path = out_dir / f"{saved_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"Saved {saved_idx} frames to {out_dir}")

    return frame_interval


# =========================
# MAIN
# =========================

rows = []

# Collect all valid mp4 files, ignoring macOS junk files
video_files = sorted([
    p for p in VIDEO_DIR.iterdir()
    if p.is_file()
    and p.suffix.lower() == ".mp4"
    and not p.name.startswith("._")
    and p.name != ".DS_Store"
])

print(f"Found {len(video_files)} video files in {VIDEO_DIR}")

for video_file in video_files:
    stem = video_file.stem   # example: video01
    vid = stem.replace("video", "")  # example: 01

    # Matching annotation file
    phase_file = PHASE_DIR / f"{stem}-phase.txt"

    # Output frame folder
    frame_dir = OUT_ROOT / stem

    if not phase_file.exists():
        print(f"Missing phase file: {phase_file}")
        continue

    # Extract frames at 1 fps
    frame_interval = extract_frames_1fps(video_file, frame_dir)

    # Read annotation file
    ann = pd.read_csv(phase_file, sep=r"\s+", engine="python")
    ann.columns = ["Frame", "Phase"]

    for _, r in ann.iterrows():
        original_frame_idx = int(r["Frame"])
        phase_name = str(r["Phase"]).strip()

        if phase_name not in PHASE_TO_ID:
            print(f"Unknown phase '{phase_name}' in {phase_file.name}, skipping")
            continue

        # Convert original 25 fps frame index to 1 fps frame index
        frame_idx_1fps = original_frame_idx // frame_interval

        img_name = f"{frame_idx_1fps:06d}.jpg"
        img_path = frame_dir / img_name

        if not img_path.exists():
            continue

        rows.append({
            "image_path": f"{stem}/{img_name}",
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

out_pkl = DF_ROOT / "cholec80_1fps.pkl"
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
    print("\nDataframe is empty. Check paths, filenames, or phase names.")
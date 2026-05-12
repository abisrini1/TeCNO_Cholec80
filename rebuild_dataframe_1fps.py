from pathlib import Path
import pandas as pd

PHASE_DIR = Path(r"E:\VC\cholec80\phase_annotations")
FRAME_ROOT = Path(r"E:\VC\cholec80_processed_1fps\crf51\frames")
DF_ROOT = Path(r"E:\VC\cholec80_processed_1fps\crf51\dataframes")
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

FRAME_INTERVAL = 25  # original annotations are at 25 fps, saved frames are at 1 fps

rows = []

video_dirs = sorted([
    p for p in FRAME_ROOT.iterdir()
    if p.is_dir() and p.name.startswith("video")
])

print(f"Found {len(video_dirs)} frame folders.")

for frame_dir in video_dirs:
    stem = frame_dir.name           # video01
    vid = int(stem.replace("video", ""))
    phase_file = PHASE_DIR / f"{stem}-phase.txt"

    if not phase_file.exists():
        print(f"Missing phase file: {phase_file}")
        continue

    ann = pd.read_csv(phase_file, sep=r"\s+", engine="python")
    ann.columns = ["Frame", "Phase"]

    for _, r in ann.iterrows():
        original_frame_idx = int(r["Frame"])
        phase_name = str(r["Phase"]).strip()

        if phase_name not in PHASE_TO_ID:
            continue

        # keep only frames that were actually saved at 1 fps
        if original_frame_idx % FRAME_INTERVAL != 0:
            continue

        frame_idx_1fps = original_frame_idx // FRAME_INTERVAL
        img_name = f"{frame_idx_1fps:06d}.jpg"
        img_path = frame_dir / img_name

        if not img_path.exists():
            continue

        rows.append({
            "image_path": f"{stem}/{img_name}",
            "class": PHASE_TO_ID[phase_name],
            "video_idx": vid,
            "tool_Grasper": 0,
            "tool_Bipolar": 0,
            "tool_Hook": 0,
            "tool_Scissors": 0,
            "tool_Clipper": 0,
            "tool_Irrigator": 0,
            "tool_SpecimenBag": 0,
        })

df = pd.DataFrame(rows)

# final safety check
df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)

out_pkl = DF_ROOT / "cholec80_1fps.pkl"
df.to_pickle(out_pkl)

print("\nDone.")
print(f"Saved dataframe: {out_pkl}")
print(f"Total unique rows: {len(df)}")
print(f"Unique image paths: {df['image_path'].nunique()}")
print(f"Unique videos: {df['video_idx'].nunique()}")
print("\nClass counts:")
print(df["class"].value_counts().sort_index())
print("\nSample rows:")
print(df.head())
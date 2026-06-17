import os, glob, shutil, subprocess, zipfile, numpy as np, cv2
from huggingface_hub import hf_hub_download

REPO    = "global-optima-research/HDTF"
ZIPNAME = "clips.zip"
N_CLIPS = 500
NFRAMES = 80
SIZE    = 128
OUT     = "clips"
TMP     = "hdtf_dl"

os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)

print(f"locating {ZIPNAME} (cached) ...", flush=True)
zpath = hf_hub_download(REPO, ZIPNAME, repo_type="dataset", local_dir=TMP)
zf = zipfile.ZipFile(zpath)
members = sorted(m for m in zf.namelist()
                 if m.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")))
print(f"{len(members)} clips in zip", flush=True)

# pick ONE clip per distinct speaker for variety.
# filenames look like  clips/WDA_TammyDuckworth_000_3240_3320.mp4
# -> speaker key = everything before the trailing _NNN_NNN_NNN
def speaker(m):
    base = os.path.basename(m).rsplit(".", 1)[0]
    parts = base.split("_")
    return "_".join(parts[:-3]) if len(parts) > 3 else base

seen, picks = set(), []
for m in members:
    s = speaker(m)
    if s not in seen:
        seen.add(s); picks.append(m)
    if len(picks) >= N_CLIPS * 2:   # grab extra in case some are too short
        break
print(f"{len(seen)} distinct speakers found; taking up to {N_CLIPS}", flush=True)

saved, first_frames = 0, []
for m in picks:
    if saved >= N_CLIPS:
        break
    local = zf.extract(m, TMP)
    d = os.path.join(OUT, f"clip_{saved:03d}")
    if os.path.exists(d): shutil.rmtree(d)
    os.makedirs(d)
    subprocess.run(["ffmpeg", "-y", "-i", local, "-frames:v", str(NFRAMES),
                    "-vf", f"scale={SIZE}:{SIZE}", f"{d}/frame_%05d.png"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pngs = sorted(glob.glob(f"{d}/*.png"))
    os.remove(local)
    if len(pngs) < NFRAMES - 2:
        print(f"  {os.path.basename(m)}: only {len(pngs)} frames -> skip")
        shutil.rmtree(d); continue
    first_frames.append(cv2.imread(pngs[0]))
    print(f"  clip_{saved:03d}  {len(pngs)}f  <- {speaker(m)}", flush=True)
    saved += 1

print(f"\nsaved {saved} clips x {NFRAMES} frames @ {SIZE}px in {OUT}/")

if first_frames:
    cols = 10; rows = (len(first_frames)+cols-1)//cols; t = SIZE//2
    grid = np.zeros((rows*t, cols*t, 3), np.uint8)
    for i, fr in enumerate(first_frames):
        r, c = divmod(i, cols)
        grid[r*t:(r+1)*t, c*t:(c+1)*t] = cv2.resize(fr, (t, t))
    cv2.imwrite(f"{OUT}/preview_grid.png", grid)
    print(f"wrote {OUT}/preview_grid.png")
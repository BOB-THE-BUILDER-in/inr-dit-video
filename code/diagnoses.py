import torch, numpy as np, cv2, glob, os

OUT = "bet2_out"
CLIPS_DIR = "clips"
SIZE = 128

ckpt = torch.load(f"{OUT}/bet2.pt", map_location="cpu")
Z = ckpt["Z"].numpy()                      # (C, LATENT)
C = Z.shape[0]
print(f"{C} latents, dim {Z.shape[1]}")

# thumbnail (first frame) of each clip, for visual neighbor checks
clip_dirs = sorted(glob.glob(f"{CLIPS_DIR}/clip_*"))
thumbs = [cv2.resize(cv2.imread(sorted(glob.glob(f'{d}/*.png'))[0]), (64, 64)) for d in clip_dirs]

# ---- 1. distance structure ----
zc = Z - Z.mean(0)
D = np.linalg.norm(zc[:, None] - zc[None, :], axis=-1)
np.fill_diagonal(D, np.inf)
print(f"\nnearest-neighbour distances: min {D.min():.3f}  median {np.median(D.min(1)):.3f}  "
      f"max(of NN) {D.min(1).max():.3f}")
print(f"overall pairwise: mean {D[np.isfinite(D)].mean():.3f}")

# the collapsed pair (the min-dist=0 from before)
i, j = np.unravel_index(np.argmin(D), D.shape)
print(f"closest pair: clip {i} <-> clip {j}  (dist {D[i,j]:.4f})")

# ---- 2. do nearest latents correspond to similar-looking clips? ----
flat = np.stack([t.astype(np.float32).reshape(-1) for t in thumbs])
Dpix = np.linalg.norm(flat[:, None] - flat[None, :], axis=-1)
np.fill_diagonal(Dpix, np.inf)
agree = 0
for c in range(C):
    lat_nn = D[c].argmin()
    pix_rank = (Dpix[c] < Dpix[c, lat_nn]).sum()   # how many clips are visually closer than the latent-NN
    if pix_rank <= C * 0.2:                         # latent-NN is in the visually-closest 20%
        agree += 1
print(f"\nlatent neighbours that are also visually-similar: {agree}/{C} "
      f"({100*agree/C:.0f}%)  -- high% = structured, ~random(20%) = scattered")

# ---- 3. visual: montage of each clip next to its latent-nearest-neighbour ----
rows = []
for c in range(C):
    nn = D[c].argmin()
    pair = np.concatenate([thumbs[c], np.full((64,4,3),255,np.uint8), thumbs[nn]], axis=1)
    rows.append(pair)
per = 5
grid_rows = []
for r in range(0, C, per):
    chunk = rows[r:r+per]
    while len(chunk) < per: chunk.append(np.full_like(rows[0], 255))
    grid_rows.append(np.concatenate(chunk, axis=1))
cv2.imwrite(f"{OUT}/latent_neighbours.png", np.concatenate(grid_rows, axis=0))
print(f"saved {OUT}/latent_neighbours.png  (each: clip | its latent-nearest-neighbour)")

# ---- 4. 2D PCA scatter of the latents ----
U, S, Vt = np.linalg.svd(zc, full_matrices=False)
xy = zc @ Vt[:2].T
canvas = np.full((520, 520, 3), 255, np.uint8)
xy -= xy.min(0); xy /= (xy.max(0) + 1e-9); xy = (xy * 440 + 36).astype(int)
for c in range(C):
    x, y = xy[c]
    th = cv2.resize(thumbs[c], (28, 28))
    canvas[y-14:y+14, x-14:x+14] = th
cv2.imwrite(f"{OUT}/latent_pca.png", canvas)
var2 = (S[:2]**2).sum() / (S**2).sum()
print(f"saved {OUT}/latent_pca.png  (faces placed by latent PCA; top-2 capture {var2*100:.0f}% variance)")
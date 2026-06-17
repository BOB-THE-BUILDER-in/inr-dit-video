import torch, torch.nn as nn, numpy as np, cv2, math, time, glob, os

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---------------- config ----------------
CLIPS_DIR = "clips"
NFRAMES   = 80
SIZE      = 128
PATCH     = 16
LATENT    = 32           # smaller now: each code is LOCAL, does less
LT        = 8            # time-slots (80 frames squished into 8 groups)
H, LAYERS, W0 = 512, 6, 30.0
BATCH     = 8192
LR_NET    = 1e-4
LR_Z      = 1e-3
STEPS     = 8000
CKPT_EVERY= 1000
OUT       = "bet2_grid_out"

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True)

clip_dirs = sorted(glob.glob(f"{CLIPS_DIR}/clip_*"))
C = len(clip_dirs)
GY, GX = SIZE // PATCH, SIZE // PATCH
P_OUT = PATCH * PATCH * 3
print(f"{C} clips on {DEV} | latent GRID {LT}x{GY}x{GX} x {LATENT}-dim per clip", flush=True)

def load_clip_patches(d):
    pngs = sorted(glob.glob(f"{d}/*.png"))[:NFRAMES]
    vid = np.stack([cv2.imread(p)[..., ::-1] for p in pngs]).astype(np.float32) / 255.0
    v = torch.tensor(vid)
    return (v.reshape(NFRAMES, GY, PATCH, GX, PATCH, 3)
             .permute(0, 1, 3, 2, 4, 5).reshape(NFRAMES, GY, GX, P_OUT))

data = torch.stack([load_clip_patches(d) for d in clip_dirs]).to(DEV)
tax  = torch.linspace(-1, 1, NFRAMES, device=DEV)
pyax = torch.linspace(-1, 1, GY, device=DEV)
pxax = torch.linspace(-1, 1, GX, device=DEV)
tt, yy, xx = torch.meshgrid(tax, pyax, pxax, indexing="ij")
coord_grid = torch.stack([xx, yy, tt], -1).reshape(-1, 3)
targets = data.reshape(C, -1, P_OUT)
PPC = coord_grid.shape[0]

# map each flat patch index -> (time-slot, grid-row, grid-col)
ar = torch.arange(PPC, device=DEV)
pi_t  = ar // (GY*GX)
pi_gy = (ar % (GY*GX)) // GX
pi_gx = ar % GX
pi_slot = (pi_t * LT // NFRAMES).clamp(max=LT-1)

# ---------------- THE CHANGE: a GRID of local codes per clip ----------------
Z = nn.Parameter((torch.randn(C, LT, GY, GX, LATENT, device=DEV) * 0.01))

class Sine(nn.Module):
    def forward(self, x): return torch.sin(W0 * x)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [LATENT + 3] + [H]*(LAYERS-1) + [P_OUT]; L = []
        for k in range(len(dims)-1):
            lin = nn.Linear(dims[k], dims[k+1])
            with torch.no_grad():
                if k == 0: lin.weight.uniform_(-1/dims[k], 1/dims[k])
                else:
                    b = math.sqrt(6/dims[k])/W0; lin.weight.uniform_(-b, b)
            L.append(lin)
            if k < len(dims)-2: L.append(Sine())
        self.net = nn.Sequential(*L)
    def forward(self, z, coord):
        return self.net(torch.cat([z, coord], -1))

dec = Decoder().to(DEV)
opt = torch.optim.Adam([{"params": dec.parameters(), "lr": LR_NET},
                        {"params": [Z],              "lr": LR_Z}])
print(f"decoder {sum(p.numel() for p in dec.parameters())/1e6:.2f}M params + "
      f"{C}x{LT*GY*GX} local codes ({Z.numel()/1e3:.0f}K latent numbers)", flush=True)

# ---------------- render a frame from a latent GRID (LT,GY,GX,LATENT) ----------------
def render_frame(Zg, ti):
    slot = min(ti * LT // NFRAMES, LT-1)
    c = coord_grid.reshape(NFRAMES, GY, GX, 3)[ti].reshape(-1, 3)
    zc = Zg[slot].reshape(-1, LATENT)
    with torch.no_grad():
        out = dec(zc, c).clamp(0, 1).reshape(GY, GX, PATCH, PATCH, 3)
    return out.permute(0, 2, 1, 3, 4).reshape(SIZE, SIZE, 3)

def recon_psnr():
    tot = 0.0
    for ci in range(C):
        mse = 0.0
        for ti in range(0, NFRAMES, 20):
            pred = render_frame(Z[ci].detach(), ti)
            gt = data[ci, ti].reshape(GY, GX, PATCH, PATCH, 3).permute(0,2,1,3,4).reshape(SIZE,SIZE,3)
            mse += ((pred - gt)**2).mean().item()
        tot += -10*math.log10(max(mse/len(range(0,NFRAMES,20)), 1e-10))
    return tot / C

# ---------------- train ----------------
t0 = time.time()
for step in range(STEPS + 1):
    ci = torch.randint(0, C, (BATCH,), device=DEV)
    pi = torch.randint(0, PPC, (BATCH,), device=DEV)
    z = Z[ci, pi_slot[pi], pi_gy[pi], pi_gx[pi]]      # local code for THIS patch
    coord = coord_grid[pi]
    loss = ((dec(z, coord) - targets[ci, pi])**2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % CKPT_EVERY == 0:
        print(f"step {step:6d}  loss {loss.item():.5f}  recon~PSNR {recon_psnr():5.2f} dB  [{time.time()-t0:4.0f}s]", flush=True)

torch.save({"dec": dec.state_dict(), "Z": Z.detach().cpu()}, f"{OUT}/bet2_grid.pt")

# ---------------- recon check: clip vs its reconstruction ----------------
strip = []
for ti in [0, NFRAMES//2, NFRAMES-1]:
    pr = (render_frame(Z[0].detach(), ti).cpu().numpy()[..., ::-1]*255).astype(np.uint8)
    gt = (data[0, ti].reshape(GY,GX,PATCH,PATCH,3).permute(0,2,1,3,4).reshape(SIZE,SIZE,3)
          .cpu().numpy()[..., ::-1]*255).astype(np.uint8)
    strip.append(np.concatenate([gt, pr], axis=1))
cv2.imwrite(f"{OUT}/recon_clip0.png", np.concatenate(strip, axis=0))

# ---------------- interpolation (lerp the whole grids) for reference ----------------
mid_t = NFRAMES // 2
rows = []
for A, Bc in [(0, C//2), (1, C-1), (3, 30)]:
    ZA, ZB = Z[A].detach(), Z[Bc].detach()
    s = []
    for al in [0.0, 0.25, 0.5, 0.75, 1.0]:
        s.append((render_frame((1-al)*ZA + al*ZB, mid_t).cpu().numpy()[..., ::-1]*255).astype(np.uint8))
    rows.append(np.concatenate(s, axis=1))
cv2.imwrite(f"{OUT}/interp_grid.png", np.concatenate(rows, axis=0))
print(f"\nsaved {OUT}/recon_clip0.png  and  {OUT}/interp_grid.png")
print("recon should be SHARP now (local codes). interp = reference only.")
EOF
import torch, torch.nn as nn, numpy as np, cv2, math, time, glob, os

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---------------- config (must match the grid run) ----------------
GRID_CKPT = "bet2_grid_out/bet2_grid.pt"
NFRAMES, SIZE, PATCH = 80, 128, 16
LATENT, LT = 32, 8
H, LAYERS, W0 = 512, 6, 30.0
GY = GX = SIZE // PATCH
P_OUT = PATCH*PATCH*3
OUT = "bet3_out"; os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# diffusion
T_DIFF   = 1000
DSTEPS   = 8000
DCH      = 128          # denoiser width
LR       = 2e-4

# ---------------- load frozen decoder + the trained latent grids ----------------
ck = torch.load(GRID_CKPT, map_location=DEV)
Zg = ck["Z"].to(DEV)                       # (C, LT, GY, GX, LATENT)
C = Zg.shape[0]
print(f"{C} latent grids loaded, each {LT}x{GY}x{GX}x{LATENT}", flush=True)

class Sine(nn.Module):
    def forward(self, x): return torch.sin(W0 * x)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [LATENT+3] + [H]*(LAYERS-1) + [P_OUT]; L=[]
        for k in range(len(dims)-1):
            L.append(nn.Linear(dims[k], dims[k+1]))
            if k < len(dims)-2: L.append(Sine())
        self.net = nn.Sequential(*L)
    def forward(self, z, coord): return self.net(torch.cat([z, coord], -1))
dec = Decoder().to(DEV); dec.load_state_dict(ck["dec"]); dec.eval()
for p in dec.parameters(): p.requires_grad_(False)

# coord grid for decoding
tax = torch.linspace(-1,1,NFRAMES,device=DEV); pyax=torch.linspace(-1,1,GY,device=DEV); pxax=torch.linspace(-1,1,GX,device=DEV)
tt,yy,xx = torch.meshgrid(tax,pyax,pxax,indexing="ij")
coord_grid = torch.stack([xx,yy,tt],-1).reshape(NFRAMES,GY,GX,3)

def render_frame(grid, ti):                # grid: (LT,GY,GX,LATENT)
    slot = min(ti*LT//NFRAMES, LT-1)
    c = coord_grid[ti].reshape(-1,3)
    zc = grid[slot].reshape(-1, LATENT)
    with torch.no_grad():
        out = dec(zc, c).clamp(0,1).reshape(GY,GX,PATCH,PATCH,3)
    return out.permute(0,2,1,3,4).reshape(SIZE,SIZE,3)

# ---------------- normalize grids for diffusion ----------------
mean, std = Zg.mean(), Zg.std()
x0 = ((Zg - mean)/std).permute(0,4,1,2,3).contiguous()   # (C, LATENT, LT, GY, GX)

# ---------------- diffusion schedule (DDPM, predict noise) ----------------
betas = torch.linspace(1e-4, 0.02, T_DIFF, device=DEV)
alphas = 1-betas; acp = torch.cumprod(alphas, 0)
sqrt_acp = acp.sqrt(); sqrt_1macp = (1-acp).sqrt()

def temb(t, dim=128):
    half=dim//2
    fr=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/half)
    a=t[:,None].float()*fr[None]
    return torch.cat([a.sin(),a.cos()],-1)

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.tmlp = nn.Sequential(nn.Linear(128, DCH), nn.SiLU(), nn.Linear(DCH, DCH))
        self.inc  = nn.Conv3d(LATENT, DCH, 3, padding=1)
        self.m1   = nn.Conv3d(DCH, DCH, 3, padding=1)
        self.m2   = nn.Conv3d(DCH, DCH, 3, padding=1)
        self.outc = nn.Conv3d(DCH, LATENT, 3, padding=1)
        self.act  = nn.SiLU()
    def forward(self, x, t):
        te = self.tmlp(temb(t))[:,:,None,None,None]
        h = self.act(self.inc(x)) + te
        h = self.act(self.m1(h)); h = self.act(self.m2(h))
        return self.outc(h)

model = Denoiser().to(DEV)
opt = torch.optim.Adam(model.parameters(), lr=LR)
print(f"denoiser {sum(p.numel() for p in model.parameters())/1e6:.2f}M params", flush=True)

# ---------------- train ----------------
t0=time.time()
for step in range(DSTEPS+1):
    t = torch.randint(0, T_DIFF, (C,), device=DEV)
    eps = torch.randn_like(x0)
    xt = sqrt_acp[t][:,None,None,None,None]*x0 + sqrt_1macp[t][:,None,None,None,None]*eps
    pred = model(xt, t)
    loss = ((pred-eps)**2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0:
        print(f"step {step:6d}  loss {loss.item():.4f}  [{time.time()-t0:4.0f}s]", flush=True)

# ---------------- sample new grids from noise ----------------
@torch.no_grad()
def sample(n):
    x = torch.randn(n, LATENT, LT, GY, GX, device=DEV)
    for ti in range(T_DIFF-1, -1, -1):
        t = torch.full((n,), ti, device=DEV, dtype=torch.long)
        eps = model(x, t)
        a, ac, b = alphas[ti], acp[ti], betas[ti]
        x = (x - b/ (1-ac).sqrt() * eps) / a.sqrt()
        if ti > 0:
            x = x + b.sqrt()*torch.randn_like(x)
    return x

N = 6
gen = sample(N)                                   # (N, LATENT, LT, GY, GX)
gen_grids = (gen.permute(0,2,3,4,1)*std + mean)   # back to (N, LT, GY, GX, LATENT)

# montage: middle frame of each generated sample
mid = NFRAMES//2
imgs = [(render_frame(gen_grids[i], mid).cpu().numpy()[...,::-1]*255).astype(np.uint8) for i in range(N)]
row1 = np.concatenate(imgs[:3], axis=1); row2 = np.concatenate(imgs[3:], axis=1)
cv2.imwrite(f"{OUT}/generated_faces.png", np.concatenate([row1,row2],axis=0))

# one full generated video
vw = cv2.VideoWriter(f"{OUT}/generated_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (SIZE,SIZE))
for ti in range(NFRAMES):
    vw.write((render_frame(gen_grids[0], ti).cpu().numpy()[...,::-1]*255).astype(np.uint8))
vw.release()
print(f"\nsaved {OUT}/generated_faces.png (6 samples) and {OUT}/generated_clip.mp4")
print("face-like = pipeline works (likely memorized). noise = broken/too hard.")
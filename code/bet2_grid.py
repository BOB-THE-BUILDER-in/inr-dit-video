import torch, torch.nn as nn, numpy as np, cv2, math, time, glob, os, random

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

CLIPS_DIR = "clips"
NFRAMES, SIZE, PATCH = 80, 128, 16
LATENT, LT = 32, 8
H, LAYERS, W0 = 512, 6, 30.0
BATCH = 8192
LR_NET, LR_Z = 1e-4, 5e-4        # lower LR_Z than before (was unstable at 1e-3)
STEPS = 20000                    # more grids -> more steps to converge
CKPT_EVERY = 2000
GRAD_CLIP = 1.0                  # stops the blow-ups we saw last run
OUT = "bet2_grid_out"

DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)

clip_dirs = sorted(glob.glob(f"{CLIPS_DIR}/clip_*"))
C = len(clip_dirs)
GY = GX = SIZE // PATCH
P_OUT = PATCH*PATCH*3
print(f"{C} clips on {DEV} | grid {LT}x{GY}x{GX}x{LATENT}", flush=True)

def load_clip_patches(d):                      # returns uint8 (NFRAMES,GY,GX,P_OUT)
    pngs = sorted(glob.glob(f"{d}/*.png"))[:NFRAMES]
    vid = np.stack([cv2.imread(p)[..., ::-1] for p in pngs])
    v = torch.tensor(vid, dtype=torch.uint8)
    return (v.reshape(NFRAMES, GY, PATCH, GX, PATCH, 3)
             .permute(0,1,3,2,4,5).reshape(NFRAMES, GY, GX, P_OUT).contiguous())

print("loading clips...", flush=True)
chunks = []
for i, d in enumerate(clip_dirs):
    chunks.append(load_clip_patches(d))
    if (i+1) % 100 == 0: print(f"  {i+1}/{C}", flush=True)
data = torch.stack(chunks).to(DEV)             # uint8 (C,NFRAMES,GY,GX,P_OUT)
print(f"data {tuple(data.shape)} uint8  ({data.numel()/1e9:.2f} GB)", flush=True)
targets = data.reshape(C, -1, P_OUT)           # uint8

tax = torch.linspace(-1,1,NFRAMES,device=DEV); pyax=torch.linspace(-1,1,GY,device=DEV); pxax=torch.linspace(-1,1,GX,device=DEV)
tt,yy,xx = torch.meshgrid(tax,pyax,pxax,indexing="ij")
coord_grid = torch.stack([xx,yy,tt],-1).reshape(-1,3)
PPC = coord_grid.shape[0]
ar = torch.arange(PPC, device=DEV)
pi_t=ar//(GY*GX); pi_gy=(ar%(GY*GX))//GX; pi_gx=ar%GX
pi_slot=(pi_t*LT//NFRAMES).clamp(max=LT-1)

Z = nn.Parameter(torch.randn(C, LT, GY, GX, LATENT, device=DEV)*0.01)

class Sine(nn.Module):
    def forward(self, x): return torch.sin(W0*x)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims=[LATENT+3]+[H]*(LAYERS-1)+[P_OUT]; L=[]
        for k in range(len(dims)-1):
            lin=nn.Linear(dims[k],dims[k+1])
            with torch.no_grad():
                if k==0: lin.weight.uniform_(-1/dims[k],1/dims[k])
                else: b=math.sqrt(6/dims[k])/W0; lin.weight.uniform_(-b,b)
            L.append(lin)
            if k<len(dims)-2: L.append(Sine())
        self.net=nn.Sequential(*L)
    def forward(self,z,c): return self.net(torch.cat([z,c],-1))

dec = Decoder().to(DEV)
opt = torch.optim.Adam([{"params":dec.parameters(),"lr":LR_NET},
                        {"params":[Z],"lr":LR_Z}])
print(f"decoder {sum(p.numel() for p in dec.parameters())/1e6:.2f}M + {C*LT*GY*GX} codes", flush=True)

def render_frame(grid, ti):
    slot=min(ti*LT//NFRAMES,LT-1)
    c=coord_grid.reshape(NFRAMES,GY,GX,3)[ti].reshape(-1,3)
    with torch.no_grad():
        out=dec(grid[slot].reshape(-1,LATENT),c).clamp(0,1).reshape(GY,GX,PATCH,PATCH,3)
    return out.permute(0,2,1,3,4).reshape(SIZE,SIZE,3)

def recon_psnr():
    tot=0.0; samp=random.sample(range(C), min(C,30))   # subsample clips for speed
    for ci in samp:
        mse=0.0
        for ti in range(0,NFRAMES,20):
            pred=render_frame(Z[ci].detach(),ti)
            gt=(data[ci,ti].float()/255.).reshape(GY,GX,PATCH,PATCH,3).permute(0,2,1,3,4).reshape(SIZE,SIZE,3)
            mse+=((pred-gt)**2).mean().item()
        tot+=-10*math.log10(max(mse/len(range(0,NFRAMES,20)),1e-10))
    return tot/len(samp)

t0=time.time()
for step in range(STEPS+1):
    ci=torch.randint(0,C,(BATCH,),device=DEV)
    pi=torch.randint(0,PPC,(BATCH,),device=DEV)
    z=Z[ci,pi_slot[pi],pi_gy[pi],pi_gx[pi]]
    tgt=targets[ci,pi].float()/255.
    loss=((dec(z,coord_grid[pi])-tgt)**2).mean()
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(dec.parameters(), GRAD_CLIP)
    torch.nn.utils.clip_grad_norm_([Z], GRAD_CLIP)
    opt.step()
    if step % CKPT_EVERY == 0:
        print(f"step {step:6d}  loss {loss.item():.5f}  recon~PSNR {recon_psnr():5.2f} dB  [{time.time()-t0:4.0f}s]", flush=True)

torch.save({"dec":dec.state_dict(),"Z":Z.detach().cpu()}, f"{OUT}/bet2_grid.pt")
print(f"saved {OUT}/bet2_grid.pt  ({C} grids)")
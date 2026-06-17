import torch, torch.nn as nn, numpy as np, cv2, math, glob, os

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

GRID_CKPT = "bet2_grid_out/bet2_grid.pt"
DIT_CKPT  = sorted(glob.glob("bet3_dit_out/dit_*.pt"))[-1]   # latest
NFRAMES, SIZE, PATCH = 80, 128, 16
LATENT, LT = 32, 8
H, LAYERS, W0 = 512, 6, 30.0
DMODEL, NHEAD, NLAYER = 256, 8, 6
T_DIFF = 1000
GY = GX = SIZE//PATCH; P_OUT = PATCH*PATCH*3; NTOK = LT*GY*GX
OUT = "bet3_dit_out"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using DiT ckpt: {DIT_CKPT}", flush=True)

ck = torch.load(GRID_CKPT, map_location=DEV); Zg = ck["Z"].to(DEV); C = Zg.shape[0]

class Sine(nn.Module):
    def forward(self,x): return torch.sin(W0*x)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims=[LATENT+3]+[H]*(LAYERS-1)+[P_OUT]; L=[]
        for k in range(len(dims)-1):
            L.append(nn.Linear(dims[k],dims[k+1]))
            if k<len(dims)-2: L.append(Sine())
        self.net=nn.Sequential(*L)
    def forward(self,z,c): return self.net(torch.cat([z,c],-1))
dec=Decoder().to(DEV); dec.load_state_dict(ck["dec"]); dec.eval()

tax=torch.linspace(-1,1,NFRAMES,device=DEV); pyax=torch.linspace(-1,1,GY,device=DEV); pxax=torch.linspace(-1,1,GX,device=DEV)
tt,yy,xx=torch.meshgrid(tax,pyax,pxax,indexing="ij")
coord_grid=torch.stack([xx,yy,tt],-1).reshape(NFRAMES,GY,GX,3)
def render(grid,ti):
    slot=min(ti*LT//NFRAMES,LT-1); c=coord_grid[ti].reshape(-1,3)
    with torch.no_grad():
        out=dec(grid[slot].reshape(-1,LATENT),c).clamp(0,1).reshape(GY,GX,PATCH,PATCH,3)
    return out.permute(0,2,1,3,4).reshape(SIZE,SIZE,3)
def to_img(grid,ti): return (render(grid,ti).cpu().numpy()[...,::-1]*255).astype(np.uint8)

mean,std = Zg.mean(), Zg.std()
x0 = ((Zg-mean)/std).reshape(C,NTOK,LATENT)

betas=torch.linspace(1e-4,0.02,T_DIFF,device=DEV); alphas=1-betas; acp=torch.cumprod(alphas,0)
sacp=acp.sqrt(); s1m=(1-acp).sqrt()
def temb(t,dim=DMODEL):
    half=dim//2; fr=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/half)
    a=t[:,None].float()*fr[None]; return torch.cat([a.sin(),a.cos()],-1)
class DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(LATENT,DMODEL); self.pos=nn.Parameter(torch.randn(1,NTOK,DMODEL)*0.02)
        self.tproj=nn.Sequential(nn.Linear(DMODEL,DMODEL),nn.SiLU(),nn.Linear(DMODEL,DMODEL))
        layer=nn.TransformerEncoderLayer(DMODEL,NHEAD,DMODEL*4,batch_first=True,activation="gelu",dropout=0.0,norm_first=True)
        self.tf=nn.TransformerEncoder(layer,NLAYER); self.out=nn.Linear(DMODEL,LATENT)
    def forward(self,x,t): return self.out(self.tf(self.inp(x)+self.pos+self.tproj(temb(t))[:,None,:]))
model=DiT().to(DEV); model.load_state_dict(torch.load(DIT_CKPT,map_location=DEV)["model"]); model.eval()

mid=NFRAMES//2
# ---- TEST A: decoder sanity -- decode a REAL grid straight (no DiT) ----
realA = to_img(Zg[0], mid)

# ---- TEST B: partial denoise -- noise a real grid to t=T0, denoise back ----
@torch.no_grad()
def denoise_from(x_clean_norm, T0):
    eps=torch.randn_like(x_clean_norm)
    x=sacp[T0]*x_clean_norm + s1m[T0]*eps
    for ti in range(T0,-1,-1):
        t=torch.full((x.shape[0],),ti,device=DEV,dtype=torch.long)
        e=model(x,t); a,ac,b=alphas[ti],acp[ti],betas[ti]
        x=(x-b/(1-ac).sqrt()*e)/a.sqrt()
        if ti>0: x=x+b.sqrt()*torch.randn_like(x)
    return x

rows=[]
for ci in [0,1,2]:
    clean = x0[ci:ci+1]
    real  = to_img(Zg[ci], mid)
    out200 = (denoise_from(clean,200)[0]*std+mean).reshape(LT,GY,GX,LATENT)
    out999 = (denoise_from(clean,T_DIFF-1)[0]*std+mean).reshape(LT,GY,GX,LATENT)
    rows.append(np.concatenate([real, to_img(out200,mid), to_img(out999,mid)], axis=1))
cv2.imwrite(f"{OUT}/diag.png", np.concatenate(rows,axis=0))
print(f"\nsaved {OUT}/diag.png", flush=True)
print("columns: [real grid decoded] | [denoise from light noise t=200] | [denoise from full noise t=999]")
print("col1 sharp + col2 sharp = decoder OK & DiT denoises -> just undertrained from pure noise.")
print("col1 sharp but col2 garbage = DiT broken. col1 garbage = decoder/normalization bug.")
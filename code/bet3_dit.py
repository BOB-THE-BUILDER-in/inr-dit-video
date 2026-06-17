import torch, torch.nn as nn, numpy as np, cv2, math, time, os, glob

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

GRID_CKPT = "bet2_grid_out/bet2_grid.pt"
NFRAMES, SIZE, PATCH = 80, 128, 16
LATENT, LT = 32, 8
H, LAYERS, W0 = 512, 6, 30.0
GY = GX = SIZE // PATCH
P_OUT = PATCH*PATCH*3
OUT = "bet3_dit_out"; os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

T_DIFF = 1000
DSTEPS = 12000
BATCH  = 64
DMODEL, NHEAD, NLAYER = 256, 8, 6
LR = 3e-4
LOG_EVERY  = 25          # print loss this often
CKPT_EVERY = 1000        # save model + sample faces this often
RESUME = True            # pick up from latest checkpoint if present

ck = torch.load(GRID_CKPT, map_location=DEV)
Zg = ck["Z"].to(DEV)
C = Zg.shape[0]; NTOK = LT*GY*GX
print(f"{C} grids | {NTOK} tokens", flush=True)

class Sine(nn.Module):
    def forward(self, x): return torch.sin(W0*x)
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
for p in dec.parameters(): p.requires_grad_(False)

tax=torch.linspace(-1,1,NFRAMES,device=DEV); pyax=torch.linspace(-1,1,GY,device=DEV); pxax=torch.linspace(-1,1,GX,device=DEV)
tt,yy,xx=torch.meshgrid(tax,pyax,pxax,indexing="ij")
coord_grid=torch.stack([xx,yy,tt],-1).reshape(NFRAMES,GY,GX,3)
def render_frame(grid, ti):
    slot=min(ti*LT//NFRAMES,LT-1); c=coord_grid[ti].reshape(-1,3)
    with torch.no_grad():
        out=dec(grid[slot].reshape(-1,LATENT),c).clamp(0,1).reshape(GY,GX,PATCH,PATCH,3)
    return out.permute(0,2,1,3,4).reshape(SIZE,SIZE,3)

mean,std = Zg.mean(), Zg.std()
x0 = ((Zg-mean)/std).reshape(C, NTOK, LATENT).contiguous()

betas=torch.linspace(1e-4,0.02,T_DIFF,device=DEV); alphas=1-betas; acp=torch.cumprod(alphas,0)
sacp=acp.sqrt(); s1m=(1-acp).sqrt()
def temb(t,dim=DMODEL):
    half=dim//2; fr=torch.exp(-math.log(10000)*torch.arange(half,device=t.device)/half)
    a=t[:,None].float()*fr[None]; return torch.cat([a.sin(),a.cos()],-1)

class DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(LATENT,DMODEL)
        self.pos=nn.Parameter(torch.randn(1,NTOK,DMODEL)*0.02)
        self.tproj=nn.Sequential(nn.Linear(DMODEL,DMODEL),nn.SiLU(),nn.Linear(DMODEL,DMODEL))
        layer=nn.TransformerEncoderLayer(DMODEL,NHEAD,DMODEL*4,batch_first=True,activation="gelu",dropout=0.0,norm_first=True)
        self.tf=nn.TransformerEncoder(layer,NLAYER)
        self.out=nn.Linear(DMODEL,LATENT)
    def forward(self,x,t):
        h=self.inp(x)+self.pos+self.tproj(temb(t))[:,None,:]
        return self.out(self.tf(h))

model=DiT().to(DEV); opt=torch.optim.Adam(model.parameters(),lr=LR)
print(f"DiT {sum(p.numel() for p in model.parameters())/1e6:.2f}M params", flush=True)

@torch.no_grad()
def sample(n):
    x=torch.randn(n,NTOK,LATENT,device=DEV)
    for ti in range(T_DIFF-1,-1,-1):
        t=torch.full((n,),ti,device=DEV,dtype=torch.long)
        eps=model(x,t); a,ac,b=alphas[ti],acp[ti],betas[ti]
        x=(x-b/(1-ac).sqrt()*eps)/a.sqrt()
        if ti>0: x=x+b.sqrt()*torch.randn_like(x)
    return x

def save_ckpt(step):
    torch.save({"model":model.state_dict(),"opt":opt.state_dict(),"step":step}, f"{OUT}/dit_{step:06d}.pt")
    model.eval()
    gen=(sample(6)*std+mean).reshape(6,LT,GY,GX,LATENT); mid=NFRAMES//2
    imgs=[(render_frame(gen[i],mid).cpu().numpy()[...,::-1]*255).astype(np.uint8) for i in range(6)]
    cv2.imwrite(f"{OUT}/gen_{step:06d}.png", np.concatenate([np.concatenate(imgs[:3],1),np.concatenate(imgs[3:],1)],0))
    model.train()
    print(f"   [ckpt {step}] saved dit_{step:06d}.pt + gen_{step:06d}.png", flush=True)

start=0
if RESUME:
    cks=sorted(glob.glob(f"{OUT}/dit_*.pt"))
    if cks:
        st=torch.load(cks[-1],map_location=DEV); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start=st["step"]+1
        print(f"resumed from {cks[-1]} @ step {start}", flush=True)

t0=time.time()
for step in range(start, DSTEPS+1):
    idx=torch.randint(0,C,(BATCH,),device=DEV); xb=x0[idx]
    t=torch.randint(0,T_DIFF,(BATCH,),device=DEV); eps=torch.randn_like(xb)
    xt=sacp[t][:,None,None]*xb+s1m[t][:,None,None]*eps
    loss=((model(xt,t)-eps)**2).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    if step%LOG_EVERY==0:
        print(f"step {step:6d}  loss {loss.item():.4f}  [{time.time()-t0:4.0f}s]", flush=True)
    if step%CKPT_EVERY==0 and step>start:
        save_ckpt(step)

save_ckpt(DSTEPS)
print("done.", flush=True)
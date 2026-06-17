# INR-DiT Video

![generated faces from noise](samples/gen_012000.png)
*Faces generated from pure noise. Below: how structure emerges over training (1k → 12k steps).*
![training progression](samples/gen_001000.png)

A from-scratch generative video pipeline that diffuses a **neural representation**, not pixels.

**Pipeline:** noise -> DiT (generates a latent grid) -> INR decoder (renders patches) -> video.

- **Representation:** each clip is compressed into a grid of small latent codes (8x8x8 x 32-dim).
- **Decoder (INR):** a shared coordinate network `f(code, x, y, t) -> patch`. Frozen during generation.
- **Generator (DiT):** a diffusion transformer over the grid cells; every cell attends to every other,
  so it composes a globally-coherent frame instead of locally-correct mush.

## Status
End-to-end working: the DiT generates coherent face structure from pure noise (see `samples/`).
Trained on 337 talking-head clips. Quality ceiling currently set by decoder sharpness + data scale.

## Weights
Checkpoints (decoder + 337 latent grids, and the trained DiT) are on HuggingFace:
https://huggingface.co/bobthebuilderinternational/inr-dit-video

## Data
Trained on the HDTF talking-face dataset (not redistributed here). A few illustrative training
frames are in `data_samples/`. Get the full dataset from the original source:
https://github.com/MRzzm/HDTF

## Scripts
- `bet2_grid*.py` - fit the shared decoder + per-clip latent grids
- `bet3_dit.py`   - DiT diffusion over the grids (the generator)
- `dit_diag.py`   - diagnostic: decode real grids / denoise from light vs heavy noise

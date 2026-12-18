import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.data.preprocessing import load_line_image
from src.models.sar import SAR
from src.models.sar.tokenizer import Tokenizer


def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--checkpoint",default="outputs/sar/best.pt")
    p.add_argument("--text",default=""); p.add_argument("--out",default="outputs/sar/visualizations/example.png"); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(a.checkpoint,map_location=device,weights_only=False); tok=Tokenizer.load(Path(a.checkpoint).parent/"vocabulary.json")
    model=SAR(len(tok.tokens),**ck["config"]["model"]).to(device); model.load_state_dict(ck["model"]); model.eval()
    im=Image.open(a.image).convert("RGB")
    x=load_line_image(a.image,ck["config"]["data"]["image_height"],ck["config"]["data"]["max_width"]).unsqueeze(0).to(device)
    with torch.inference_mode(): ids,att=model.predict(x,ck["config"]["model"]["max_decode_length"])
    pred=tok.decode(ids[0].tolist()); chars=list(pred); maps=att[0,:len(chars)].cpu()
    if len(chars):
        n=len(chars); cols=min(8,n); rows=(n+cols-1)//cols
        fig,axes=plt.subplots(rows+1,1,figsize=(12,2.1*(rows+1)),squeeze=False)
        axes[0,0].imshow(im); axes[0,0].set_title(f"GT: {a.text or '(not supplied)'}\nPrediction: {pred}"); axes[0,0].axis("off")
        for i,ch in enumerate(chars):
            ax=axes[1+i//cols,i%cols]; ax.imshow(maps[i],cmap="magma"); ax.set_title(ch); ax.axis("off")
        for i in range(n,rows*cols): axes[1+i//cols,i%cols].axis("off")
        fig.tight_layout(); Path(a.out).parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.out,dpi=160); plt.close(fig)
    else:
        raise RuntimeError("Model emitted no visible characters; attention image not generated")


if __name__=="__main__": main()


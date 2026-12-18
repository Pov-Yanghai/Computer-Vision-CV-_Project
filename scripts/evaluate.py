"""Final test evaluation; invoke once after configuration selection on validation."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import LineDataset, collate_lines
from src.evaluation.metrics import cer, wer
from src.models.sar import SAR
from src.models.sar.tokenizer import Tokenizer


def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", default="outputs/sar/best.pt")
    p.add_argument("--manifest", default="data/manifests/cadt_test.csv"); p.add_argument("--out", default="outputs/sar/test_predictions.csv")
    a = p.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False); tok = Tokenizer.load(Path(a.checkpoint).parent / "vocabulary.json")
    model = SAR(len(tok.tokens), **ck["config"]["model"]).to(device); model.load_state_dict(ck["model"]); model.eval()
    ds = LineDataset(a.manifest, tok, height=ck["config"]["data"]["image_height"], augment=False)
    loader = DataLoader(ds, batch_size=1, collate_fn=collate_lines)
    rows = []
    with torch.inference_mode():
        for images, _, targets, metadata in loader:
            ids, _ = model.predict(images.to(device)); gt, pred = tok.decode(targets[0].tolist()), tok.decode(ids[0].tolist())
            row = metadata[0]; rows.append({"file_name":row["file_name"],"ground_truth":gt,"prediction":pred,
               "CER":cer(gt,pred),"WER":wer(gt,pred),"script":row.get("script","other"),"source":row.get("source","CADT")})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out,"w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary={"n":len(rows),"CER":sum(r["CER"] for r in rows)/max(1,len(rows)),"WER":sum(r["WER"] for r in rows)/max(1,len(rows))}
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__": main()


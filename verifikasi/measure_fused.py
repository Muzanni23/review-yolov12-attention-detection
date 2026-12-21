"""Ukur parameter/GFLOPs YOLOv12 (config repo, varian turbo) sebelum dan sesudah fuse Conv+BN, plus porsi parameter attention.
Pakai: python3 -I measure_fused.py <path-repo>"""
import sys, logging, yaml, json
repo = sys.argv[1]
sys.path.insert(0, repo)
logging.disable(logging.WARNING)
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.block import AAttn, ABlock
from ultralytics.utils.torch_utils import get_flops
torch.manual_seed(0)
with open(f"{repo}/ultralytics/cfg/models/v12/yolov12.yaml") as f:
    base = yaml.safe_load(f)
rows = []
for s in "nsmlx":
    d = dict(base); d["scale"] = s
    m = DetectionModel(d, nc=80, verbose=False).eval()
    tot = sum(p.numel() for p in m.parameters())
    fl = get_flops(m, 640)
    att = sum(p.numel() for x in m.modules() if isinstance(x, AAttn) for p in x.parameters())
    blk = sum(p.numel() for x in m.modules() if isinstance(x, ABlock) for p in x.parameters())
    n_att = sum(isinstance(x, AAttn) for x in m.modules())
    mf = m.fuse(verbose=False) if "verbose" in m.fuse.__code__.co_varnames else m.fuse()
    totf = sum(p.numel() for p in mf.parameters())
    flf = get_flops(mf, 640)
    rows.append(dict(scale=s, params=tot/1e6, gflops=fl, params_fused=totf/1e6, gflops_fused=flf,
                     n_attn=n_att, attn_share=100*att/tot, ablock_share=100*blk/tot))
    print(f"{s}: unfused {tot/1e6:.3f}M {fl:.2f}G | fused {totf/1e6:.3f}M {flf:.2f}G | AAttn {n_att}, attn {100*att/tot:.1f}%, ABlock {100*blk/tot:.1f}%")
json.dump(rows, open("measured.json", "w"), indent=1)

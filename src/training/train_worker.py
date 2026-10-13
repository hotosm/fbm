# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch", "torchvision", "transformers>=4.56", "datasets", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "pillow", "rasterio"]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]  # the default wheel is built for CUDA 13, which needs driver 580+; the rented machines have 570 (CUDA 12.8)
# torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
# ///
# runs ON the GPU VM (shipped and started by train.py, which also tears the VM down): trains the fixed asymmetric building segmenter on any HF dataset
# model + loss are LundAISociety's (branch lundai/feat/asymmetric-loss, run.py): frozen DINOv3-ViT-S taps blocks 2/5/8/11 -> trainable decoder -> 3 logits
# (interior seeds, building perimeter, contact dams) trained with the asymmetric 3-channel BCE+Dice loss on soft border/contact targets, constant-lr AdamW, defaults of train_asymmetric_contact.sh
# speed: every CPU job happens once, up front. images and the 3 target channels are computed from the `labels` geometry into uint8 memmaps on local disk (JPEGs are decoded
# on the GPU with nvJPEG), then training is GPU only: augmentation on the GPU, bf16, torch.compile, SDPA (flash) attention
# the encoder is frozen but sees different pixels every step (augmentation), so it runs in the loop
# deviation from run.py, on purpose: it builds targets AFTER augmenting (per-instance erosion on the augmented mask, on the CPU). here they are built once, then crop/flip
# is applied to the 3 target channels, so a crop with scale s makes the perimeter 1/sqrt(s) (<=1.2x) px wide instead of 1 px. also: no gold-benchmark eval (needs polymetrics + the
# benchmark geojson), val loss + per-channel IoU/F1 at 0.5 instead; the noise strength and colour-jitter split are kornia approximations of the albumentations ones
import argparse
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
import traceback
import multiprocessing
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
VIT, LAYERS, DIM, REGISTERS = "facebook/dinov3-vits16-pretrain-lvd1689m", (2, 5, 8, 11), 384, 4  # gated: the HF token must have accepted the licence

p = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
p.add_argument("dataset"); p.add_argument("--work", default="work"); p.add_argument("--out", default="out")
p.add_argument("--run-id", default="run"); p.add_argument("--out-repo", help="HF repo (created private) that gets runs/<run-id>/ at the end")
p.add_argument("--revision", help="dataset tag / commit")
p.add_argument("--border-radius", type=float, default=2., help="px; the border target is 1 on the outline and falls linearly to 0 at this distance, on both sides")
p.add_argument("--interior-margin", type=float, default=1., help="px; the interior target stops this far inside the outline"); p.add_argument("--contact-reach", type=float, default=2., help="px; the contact target falls linearly from 1 on the midline between two buildings to 0 at this distance from it")
p.add_argument("--contact-tail", type=float, default=.25, help="target value at the reach, decaying over another reach beyond it (0 = no tail)")
p.add_argument("--contact-max-gap", type=float, default=3.5, help="px; the contact target fades out linearly as the gap between the two buildings grows to this (0.14 of the peak at 3 px)")
p.add_argument("--train-split", default="train"); p.add_argument("--val-split", default="validation"); p.add_argument("--val-frac", type=float, default=0.02, help="held out of train if there is no val split")
p.add_argument("--seed", type=int, default=0, help="seeds the weights, the shuffling and the augmentation draws; the same seed on another dataset revision starts the same way (cudnn autotuning still makes the gpu kernels non-deterministic)")
p.add_argument("--epochs", type=int, default=15); p.add_argument("--batch-size", type=int, default=32); p.add_argument("--grad-accum", type=int, default=1, help="batches per optimizer step, for a machine that fits less than --batch-size at once (the optimizer sees batch-size x grad-accum)"); p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--img-size", type=int, default=512); p.add_argument("--limit", type=int, default=0, help="first N rows per split (smoke test)")
p.add_argument("--pq-tiles", type=int, default=2000, help="panoptic quality is computed on the first N validation tiles (0 = all); the watershed is CPU work")
p.add_argument("--pq-thresh", nargs="*", default=[], metavar="NAME=VALUE", help="override thresholds of postprocess.py for the panoptic quality, e.g. CONTACT_THRESH=0.3 INTERIOR_THRESH=0.5")
p.add_argument("--lambda-interior", type=float, default=1.0); p.add_argument("--lambda-border", type=float, default=2.0); p.add_argument("--lambda-contact", type=float, default=4.0, help="the weight of the third output, whichever --third makes it")
p.add_argument("--third", choices=["contact", "vector"], default="contact", help="what the outputs after interior and border are: the contact dams, or two channels, x and y of the unit vector towards the building's centre (its point farthest from the outline). postprocess.py turns each into instances")
p.add_argument("--max-minutes", type=float, default=0, help="stop (and still save/push) after the epoch that would cross this; 0 = no limit")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--procs", type=int, default=os.cpu_count())
p.add_argument("--no-image-skips", action="store_true", help="ablation: no raw-image branches in the decoder (the stems and the two merge blocks), so it sees the image only through the ViT; the checkpoint does not fit the inference model")
p.add_argument("--resume", action="store_true", help="continue from out/resume.pt (weights, optimizer and history after the last finished epoch; train.py puts it there on a replacement machine)")
p.add_argument("--min-sps", type=float, default=0, help="exit with code 3 if the training runs slower than this many samples/s after the warm-up: a slow machine that train.py should replace; 0 = no check")
p.add_argument("--profile", action="store_true", help="instead of training: time the training step on this machine (one reused batch vs the real loader, per section, torch.profiler) into out/profile.json, then exit; use with --limit 6000")
A = p.parse_args()
S, G, dev = A.img_size, A.img_size // 16, torch.device(A.device)
assert S % 16 == 0, "img-size must be divisible by the patch size 16"
WORK, OUT = Path(A.work), Path(A.out); WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()
def log(*a): print(f"[{time.time() - t_start:7.0f}s]", *a, flush=True)

EXIT_SLOW_HOST = 3  # also in train.py
class SlowHost(Exception): pass

# ---- performance records for later analysis: out/perf.jsonl (one json per line: a window of training steps, an epoch, the sweep) and out/system.json ----
def perf(**kw):
    with open(OUT / "perf.jsonl", "a") as f: f.write(json.dumps({"t": round(time.time() - t_start, 1), **kw}) + "\n")

def gpu_stats():  # utilisation, memory, power, clock, temperature of the GPU, from nvidia-smi
    if dev.type != "cuda": return {}
    try:
        v = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.split(",")
        return dict(zip(("gpu_util", "gpu_mem_util", "gpu_mem_mb", "gpu_power_w", "sm_clock_mhz", "gpu_temp_c"), (float(x) for x in v)))
    except Exception: return {}

def host_stats():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)  # bytes on mac, KB on linux
    return dict(load1=round(os.getloadavg()[0], 1), main_rss_mb=round(rss), **({"cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)} if dev.type == "cuda" else {}))

def system_info():
    d = dict(torch=torch.__version__, device=str(dev), cpu_count=os.cpu_count(), procs=A.procs, batch_size=A.batch_size, grad_accum=A.grad_accum, img_size=S, python=sys.version.split()[0])
    try: d["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError): pass
    if dev.type == "cuda": pr = torch.cuda.get_device_properties(0); d.update(gpu=pr.name, gpu_mem_gb=round(pr.total_memory / 2**30, 1), cuda=torch.version.cuda, **gpu_stats())
    return d

# ---- model (run.py, unchanged apart from taking the 4 tapped feature maps stacked as one tensor) ----
class ConvBlock(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o), nn.GELU(),
                                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o))
        s.act, s.shortcut = nn.GELU(), (nn.Conv2d(i, o, 1, bias=False) if i != o else nn.Identity())
    def forward(s, x): return s.act(s.block(x) + s.shortcut(x))

class Up(nn.Module):  # bilinear to an explicit size, then ConvBlock
    def __init__(s, i, o): super().__init__(); s.conv = ConvBlock(i, o)
    def forward(s, x, size): return s.conv(F.interpolate(x, size=size, mode="bilinear", align_corners=False))

class Decoder(nn.Module):
    def __init__(s, dim=DIM, h=128, n=4, out=3, image_skips=True):
        super().__init__(); s.image_skips = image_skips
        s.projections = nn.ModuleList(nn.Conv2d(dim, h, 1, bias=False) for _ in range(n))
        s.fusion_blocks = nn.ModuleList(ConvBlock(h, h) for _ in range(n))
        s.trunk = nn.Sequential(ConvBlock(h, h), ConvBlock(h, h))
        s.up1, s.up2, s.final_up, s.head = Up(h, 64), Up(64, 32), Up(32, 16), nn.Conv2d(16, out, 1)
        # the ViT only sees 16 px patches; the raw image joins at 1/4 and 1/2 of the output size (1/2 is the native tile resolution, so a skip at full size would add nothing)
        if image_skips:  # --no-image-skips leaves these out: the decoder then sees the image only through the ViT
            s.stem1 = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.GroupNorm(8, 16), nn.GELU())
            s.stem2 = nn.Sequential(nn.Conv2d(16, 32, 3, 2, 1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
            s.merge1, s.merge2 = ConvBlock(64 + 32, 64), ConvBlock(32 + 16, 32)
    def forward(s, feats, hw, img):  # feats: (B, 4, 384, g, g); img: (B, 3, H, W) normalised
        f = feats.unbind(1); y = s.fusion_blocks[0](s.projections[0](f[0]))
        for pr, bl, x in zip(s.projections[1:], s.fusion_blocks[1:], f[1:]): y = bl(y + pr(x))
        y = s.trunk(y); H, W = hw
        y = s.up1(y, (H // 4, W // 4))
        if s.image_skips: e1 = s.stem1(img); y = s.merge1(torch.cat([y, s.stem2(e1)], 1))
        y = s.up2(y, (H // 2, W // 2))
        if s.image_skips: y = s.merge2(torch.cat([y, e1], 1))
        return s.head(s.final_up(y, (H, W)))

class Soft3ChLoss(nn.Module):
    def __init__(s, li=1., lb=2., lc=4., smooth=1., third="contact"):
        super().__init__(); s.li, s.lb, s.lc, s.smooth, s.third = li, lb, lc, smooth, third
    def soft(s, lg, t):  # t is a soft target (a tent: 1 on the outline, falling linearly to 0), so a prediction that is close still scores: BCE and dice on the soft values.
        # no pos_weight: it moves the BCE optimum for a target t from p = t to p = wt / (wt + 1 - t), which bends the tent (t = .5 -> .78 at w = 3.5); the sparsity is left to dice
        pr = torch.sigmoid(lg); bce = F.binary_cross_entropy_with_logits(lg, t)
        return bce + 1 - (2 * (pr * t).sum((0, 2, 3)) + s.smooth) / (pr.sum((0, 2, 3)) + t.sum((0, 2, 3)) + s.smooth)
    def vector(s, lg, t):  # squared error of the predicted unit vector, where there is one (outside buildings the target is 0)
        v, p = t * 2 - 1, torch.sigmoid(lg) * 2 - 1; inside = (v.square().sum(1, keepdim=True) > .25).float()
        return ((p - v).square().sum(1, keepdim=True) * inside).sum() / inside.sum().clamp(min=1)
    def parts(s, lg, t):  # the three losses (interior, border, third) before the lambdas, to see their magnitudes
        third = s.vector(lg[:, 2:4], t[:, 2:4]) if s.third == "vector" else s.soft(lg[:, 2:3], t[:, 2:3])
        return torch.cat([s.soft(lg[:, 0:1], t[:, 0:1]).reshape(1), s.soft(lg[:, 1:2], t[:, 1:2]).reshape(1), third.reshape(1)])
    def forward(s, lg, t): return (s.parts(lg, t) * torch.tensor([s.li, s.lb, s.lc], device=lg.device)).sum()

def load_vit():
    from transformers import AutoModel
    return AutoModel.from_pretrained(VIT, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval().requires_grad_(False)

@torch.no_grad()
def encode(vit, x):  # normalised (B,3,S,S) -> (B,4,384,g,g); final LayerNorm on each tap, drop cls + registers (what the shipped checkpoint was trained on)
    hs = vit(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states
    return torch.stack([vit.norm(hs[i + 1])[:, 1 + REGISTERS:].reshape(len(x), G, G, DIM).permute(0, 3, 1, 2) for i in LAYERS], 1)

Z = 19  # z19 slippy-map tiles, as pipeline.tile
def tile_lon(x): return x / 2**Z * 360 - 180
def tile_lat(y): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2**Z))))

# ---- targets: the three channels of run.py (interior seeds, perimeter, contact dams), but from the exact distance of every pixel centre to the building outlines instead of
# from a rasterised instance mask. run.py fills polygons at int32 pixel coordinates (up to 1 px off) and erodes/dilates on the pixel grid, which can close a thin gap between two
# buildings and shifts every outline; here the vectors are used as they are, in pixel units of the S x S image:
#   border   = soft: 1 on the outline, falling linearly to 0 at --border-radius px, on both sides (run.py: the 1 px ring inside that an erosion removes, binary)
#   interior = inside a building, at least --interior-margin px from the outline
#   contact  = soft: 1 on the midline between the outlines of two buildings (the shared wall if they touch), linearly down to 0 at --contact-reach px from it, plus a tail
#              (--contact-tail at the reach, decaying over another reach), all faded out as the gap between the two buildings widens to --contact-max-gap px (run.py: binary, the border dilated once where two buildings dilated twice overlap)
# the outline of a piece the tile border cut leaves out the cut itself (run.py: erosion treats the image edge as foreground), exterior rings only, as in run.py
EPS_PX = 1e-3  # a ring segment within this of the tile border is the cut, not an outline
def pixel_polygons(labels, tile_xy):  # the buildings of a tile as polygons in pixels of the S x S image (y down), holes filled
    import shapely
    from shapely import wkb
    from shapely.affinity import affine_transform
    x0, y0 = tile_xy; w, n = tile_lon(x0), tile_lat(y0); e, s_ = tile_lon(x0 + 1), tile_lat(y0 + 1)
    to_px = [S / (e - w), 0, 0, -S / (n - s_), -w * S / (e - w), n * S / (n - s_)]  # lon/lat -> pixels, y down
    pieces = []
    for l in labels or []:
        g = affine_transform(wkb.loads(l["geometry"]), to_px); g = g if g.is_valid else g.buffer(0)
        pieces += [shapely.Polygon(q.exterior) for q in shapely.get_parts(g) if q.geom_type == "Polygon" and not q.is_empty and q.area > 0]
    return pieces

def rasterise(labels, tile_xy):
    import shapely
    cut = shapely.box(0, 0, S, S).exterior.buffer(EPS_PX)
    br, im, reach, gap, tail = A.border_radius, A.interior_margin, A.contact_reach, A.contact_max_gap, A.contact_tail
    interior, border = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32)
    d1, d2 = np.full((S, S), np.inf, np.float32), np.full((S, S), np.inf, np.float32)  # distance to the outline of the nearest and the second nearest building
    depth, vec = np.zeros((S, S), np.float32), np.zeros((2, S, S), np.float32)  # --third vector: of the building the pixel is deepest in (depth: its distance to the outline over the building's greatest)
    for q in pixel_polygons(labels, tile_xy):
        x_lo, y_lo, x_hi, y_hi = q.bounds; m = int(np.ceil(max(br, gap))) + 1  # beyond this a building can't change the border or the contact target
        c0, c1, r0, r1 = max(int(x_lo) - m, 0), min(int(x_hi) + m + 1, S), max(int(y_lo) - m, 0), min(int(y_hi) + m + 1, S)
        if c0 >= c1 or r0 >= r1: continue
        xs, ys = np.meshgrid(np.arange(c0, c1) + .5, np.arange(r0, r1) + .5); pts = shapely.points(xs.ravel(), ys.ravel())
        outline = q.exterior.difference(cut); inside = shapely.contains(q, pts)
        d = shapely.distance(outline, pts) if not outline.is_empty else np.full(len(pts), np.inf)
        sl = (slice(r0, r1), slice(c0, c1)); sh = xs.shape
        tb, ii = np.clip(1 - d / br, 0, 1).reshape(sh), (inside & (d >= im)).reshape(sh)  # tent on the outline, both sides
        border[sl] = np.maximum(border[sl], tb); interior[sl] = np.maximum(interior[sl], ii)
        dn = d.reshape(sh).astype(np.float32); a, b = d1[sl], d2[sl]
        d1[sl], d2[sl] = np.minimum(a, dn), np.where(dn < a, a, np.minimum(b, dn))
        if A.third == "vector" and inside.any() and np.isfinite(d[inside]).any():
            inner = inside.reshape(sh) & np.isfinite(dn); peak = dn[inner].max()
            if peak > 0:
                dep = np.where(inner, dn / peak, 0).astype(np.float32); take = dep > depth[sl]  # a pixel inside two buildings goes to the one it is deeper in
                depth[sl] = np.where(take, dep, depth[sl])
                j = np.argmax(np.where(inner, dn, -1)); cy, cx = ys.reshape(-1)[j], xs.reshape(-1)[j]  # towards the pixel farthest from the outline (the cut of the tile border is no outline, so a cut building's centre leans to the cut)
                vx, vy = cx - xs, cy - ys; nrm = np.hypot(vx, vy); nrm[nrm == 0] = 1
                vec[0][sl] = np.where(take & inner, vx / nrm, vec[0][sl]); vec[1][sl] = np.where(take & inner, vy / nrm, vec[1][sl])
    interior *= border < 1
    # contact: w = d1 + d2 is the width of the gap between the two nearest buildings at this pixel (0 for a shared wall, where d1 = d2 = the offset from the wall), m the offset from the
    # midline between their outlines. the target peaks on the midline, falls linearly with m to 0 at `reach` and then decays as a tail; a wide gap fades it out, linearly to 0 at `gap`
    with np.errstate(invalid="ignore"):  # pixels with fewer than two buildings nearby have inf here
        w, mid = d1 + d2, np.abs(d1 - d2) / 2
        contact = np.clip(1 - w / gap, 0, 1) * np.maximum(np.clip(1 - mid / reach, 0, 1), tail * np.exp(-(mid - reach) / reach))
    contact = np.where(np.isfinite(w), np.clip(contact, 0, 1), 0)
    third = [contact] if A.third == "contact" else [(vec[0] + 1) / 2, (vec[1] + 1) / 2]  # vectors stored as (v + 1) / 2: 0.5 = no vector
    return np.rint(np.stack([interior, border, *third]) * 255).astype(np.uint8)  # soft targets as 0..255

NCH = 4 if A.third == "vector" else 3  # outputs of the decoder
WHOLE = ("FLOW_MIN_PX", "FLOW_STEPS")  # thresholds that are counts, not probabilities
NAMES = ("interior", "border", A.third)  # what the metrics call the outputs (the two vector channels are one)

# ---- panoptic quality: the watershed of src/inference/postprocess.py (shipped next to this file) turns the 3 predicted maps into instances, which are matched to the label polygons
# (exact, not rasterised) at IoU > 0.5. recorded next to the pixel metrics, never used to pick the best epoch
SWEEP = {  # defaults of postprocess.py for each kind of third output, the sweep's starting point
    "contact": {"INTERIOR_THRESH": .55, "CONTACT_THRESH": .35, "FOOTPRINT_INTERIOR": .28, "FOOTPRINT_BORDER": .30, "FOOTPRINT_CONTACT": .20},
    "vector": {"FOOTPRINT_INTERIOR": .28, "FOOTPRINT_BORDER": .30, "FLOW_MIN_PX": 12, "FLOW_STEPS": 60},
}[A.third]
TH = {k: float(v) for k, v in (kv.split("=") for kv in A.pq_thresh)}  # overrides of the thresholds of postprocess.py, from --pq-thresh
assert set(TH) <= set(SWEEP), f"unknown thresholds {set(TH) - set(SWEEP)}; known: {sorted(SWEEP)}"
def pq_summary(acc, tiles):
    tp, fp, fn, iou_sum = acc; sq, rq = iou_sum / max(tp, 1), tp / max(tp + .5 * fp + .5 * fn, 1e-9)
    return {"pq": sq * rq, "sq": sq, "rq": rq, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tiles": tiles}

def pq_job(a):
    prob, labels, tile_xy, th = a
    import shapely
    from rasterio.features import shapes
    from shapely.strtree import STRtree
    import postprocess
    from postprocess import instance_map
    postprocess.THIRD = A.third
    for k, v in th.items(): setattr(postprocess, k, int(v) if k in WHOLE else v)
    inst = instance_map(prob[0], prob[1], prob[2:4] if A.third == "vector" else prob[2]); parts = {}
    for g, v in shapes(inst, mask=inst > 0): parts.setdefault(int(v), []).append(shapely.geometry.shape(g))
    pred, gt = [shapely.union_all(v) for v in parts.values()], pixel_polygons(labels, tile_xy)
    tree, used, tp, iou_sum = STRtree(gt), set(), 0, 0.
    for q in pred:
        for j in tree.query(q):
            if j in used: continue
            i = q.intersection(gt[j]).area; iou = i / (q.area + gt[j].area - i)
            if iou > .5: used.add(j); tp += 1; iou_sum += iou; break
    return tp, len(pred) - tp, len(gt) - tp, iou_sum

STORE = 256  # tiles are kept at this size (the native one) and upsampled to --img-size on the GPU: a quarter of the bytes through the loader and no 100 GB cache on disk
def decode_cpu(b):  # any format; tiffs through rasterio like scripts/asym_infer.py
    if b[:4] in (b"II*\x00", b"MM\x00*"):
        from rasterio.io import MemoryFile
        with MemoryFile(b) as m, m.open() as r: a = r.read()[:3].transpose(1, 2, 0)
    else:
        a = cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    a = a.astype(np.uint8)
    return a if a.shape[:2] == (STORE, STORE) else cv2.resize(a, (STORE, STORE), interpolation=cv2.INTER_LINEAR)

class Tiles(torch.utils.data.Dataset):  # one split; a sample is the tile image (STORE x STORE x 3 uint8) and its 3 target maps (3 x S x S uint8), both made on the fly in the loader workers
    def __init__(s, ds, idx): s.ds, s.idx = ds, idx; s.rows = ds.select_columns(["tile_x", "tile_y", "labels"])  # rows: the labels of a tile, for the panoptic quality
    def __len__(s): return len(s.idx)
    def __getitem__(s, i):
        r = s.ds[int(s.idx[i])]
        return torch.from_numpy(decode_cpu(r["image"]["bytes"])), torch.from_numpy(rasterise(r["labels"], (r["tile_x"], r["tile_y"])))

def load(split):
    from datasets import Image, load_dataset
    ds = load_dataset(A.dataset, split=split, revision=A.revision, cache_dir=str(WORK / "hf"))
    miss = [c for c in ("tile_x", "tile_y", "image", "labels") if c not in ds.column_names]
    if miss: sys.exit(f"columns {miss} not in dataset (it has {ds.column_names}): not the pipeline.layout format")
    return Tiles(ds.cast_column("image", Image(decode=False)), np.arange(min(len(ds), A.limit) if A.limit else len(ds)))

def loader(c, bs, shuffle, seed=None):  # the train loader drops the ragged tail so the compiled graph keeps one shape
    def init(_): import faulthandler; faulthandler.enable(); torch.set_num_threads(1); cv2.setNumThreads(1)  # faulthandler: a segfault in a worker leaves a stack in the log
    g = torch.Generator().manual_seed(A.seed if seed is None else seed)  # the shuffling order (and the workers' base seeds) come from this
    return torch.utils.data.DataLoader(c, batch_size=bs, shuffle=shuffle, generator=g, drop_last=shuffle, num_workers=A.procs, worker_init_fn=init, multiprocessing_context="fork",
                                       pin_memory=dev.type == "cuda", persistent_workers=shuffle, prefetch_factor=4)

def upsample(img):  # (B,STORE,STORE,3) uint8 on device -> (B,3,S,S) float in [0,1], bilinear like cv2.INTER_LINEAR
    x = img.permute(0, 3, 1, 2).float() / 255
    return x if x.shape[-1] == S else F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)

def normalise(x):  # [0,1] -> imagenet-normalised
    return (x - torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)) / torch.tensor(STD, device=dev).view(1, 3, 1, 1)

# ---- GPU augmentation: crop + D4 (image and targets together), colour + noise (image only). kornia's distributions, in plain torch: one sampling grid for crop and symmetry (so no
# host sync and no second pass), the four colour ops as separate compiled functions applied in a random order like kornia's ColorJitter ----
D4 = [[[c * (-1 if f else 1), -sn], [sn * (-1 if f else 1), c]] for f in (0, 1) for c, sn in ((1, 0), (0, 1), (-1, 0), (0, -1))]  # rotation by k * 90 degrees after an optional flip of x

def gray(x): return .299 * x[:, 0:1] + .587 * x[:, 1:2] + .114 * x[:, 2:3]
def col_brightness(x, f): return (x * f.view(-1, 1, 1, 1)).clamp(0, 1)
def col_contrast(x, f): f = f.view(-1, 1, 1, 1); return (x * f + gray(x).mean((1, 2, 3), True) * (1 - f)).clamp(0, 1)
def col_saturation(x, f): f = f.view(-1, 1, 1, 1); return ((1 - f) * gray(x) + f * x).clamp(0, 1)
def col_hue(x, h):  # a rotation of the hue by h turns, through HSV like kornia's adjust_hue
    r, g, b = x[:, 0], x[:, 1], x[:, 2]; v = x.amax(1); c = v - x.amin(1); d = c.clamp(min=1e-8)
    hh = torch.where(c == 0, torch.zeros_like(v), torch.where(v == r, ((g - b) / d) % 6, torch.where(v == g, (b - r) / d + 2, (r - g) / d + 4))) / 6
    sat = c / (v + 1e-8); hh = (hh + h.view(-1, 1, 1)) % 1.
    k = lambda n: (n + hh * 6) % 6
    ch = lambda n: v - v * sat * torch.clamp(torch.minimum(torch.minimum(k(n), 4 - k(n)), torch.ones_like(hh)), min=0)
    return torch.stack([ch(5), ch(3), ch(1)], 1)

def make_aug():
    d4 = torch.tensor(D4, dtype=torch.float32, device=dev)
    def crop_d4(x, y):  # RandomResizedCrop(scale .7-1, ratio 1) at a random position + one of the 8 symmetries; the image bilinear, the soft targets nearest (as kornia does for masks)
        B = len(x); f = torch.empty(B, device=dev).uniform_(.7, 1.).sqrt(); c = (torch.rand(B, 2, device=dev) * 2 - 1) * (1 - f).unsqueeze(1)
        r = d4[torch.randint(0, 8, (B,), device=dev)]; m = r * f.view(B, 1, 1)
        grid = F.affine_grid(torch.cat([m, c.unsqueeze(2)], 2), (B, 1, S, S), align_corners=False)
        x, y = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False), F.grid_sample(y, grid, mode="nearest", padding_mode="border", align_corners=False)
        if NCH == 4:  # a vector sampled from the source points the source's way: turn it by the inverse (the transpose) of the symmetry. the scale doesn't change a unit vector
            vx, vy = y[:, 2] * 2 - 1, y[:, 3] * 2 - 1; R = lambda i, j: r[:, i, j].view(B, 1, 1)
            y = torch.cat([y[:, :2], torch.stack([(R(0, 0) * vx + R(1, 0) * vy + 1) / 2, (R(0, 1) * vx + R(1, 1) * vy + 1) / 2], 1)], 1)
        return x, y
    ops = {"b": (torch.compile(col_brightness), 1.), "c": (torch.compile(col_contrast), 1.), "s": (torch.compile(col_saturation), 1.), "h": (torch.compile(col_hue), 0.)}
    crop_d4 = torch.compile(crop_d4)
    def jitter(x, p, **rng):  # ColorJitter(brightness, contrast, saturation, hue), applied to a random p of the samples; a factor of 1 (hue 0) leaves a sample as it is
        B = len(x); on = torch.rand(B, device=dev) < p; order = torch.randperm(4).tolist()
        for i in order:
            k = "bcsh"[i]
            if not rng.get(k): continue
            fn, ident = ops[k]; w = rng[k]
            f = torch.empty(B, device=dev).uniform_(-w, w) + (ident if k != "h" else 0.); x = fn(x, torch.where(on, f, torch.full_like(f, ident)))
        return x
    def photo(x):
        x = jitter(x, .3, b=.15, c=.15); x = jitter(x, .3, b=.1, c=.1, s=.1, h=.03)
        return x + torch.randn_like(x) * .03 * (torch.rand(len(x), device=dev) < .2).float().view(-1, 1, 1, 1)
    def aug(x, y):  # x in [0,1]
        x, y = crop_d4(x, y); return photo(x), y
    aug.geo, aug.photo = crop_d4, photo  # the parts, for profile()
    return aug

SHARED = None  # the probabilities the panoptic-quality workers read, in memory shared with them (the pool is forked after it exists): no pickling of 3 MB per tile
def shared_array(ctype, dtype, shape): return np.frombuffer(multiprocessing.RawArray(ctype, int(np.prod(shape))), dtype).reshape(shape)

def pq_job_shared(a):  # (index into SHARED, labels, tile_xy, thresholds)
    i, labels, tile_xy, th = a; prob = SHARED[i]
    return pq_job((prob if prob.dtype == np.float32 else prob.astype(np.float32) / 255, labels, tile_xy, th))

CACHE, CACHE_BYTES = {}, 0
def batches(c):  # (img, tgt) batches of --batch-size in order. the validation split is the same every epoch, so the batches (decoded tiles + rasterised targets, ~1 MB each) are kept in RAM after the first pass
    global CACHE_BYTES
    if id(c) in CACHE: yield from CACHE[id(c)]; return
    out, size = [], 0
    for img, tgt in loader(c, A.batch_size, False):
        out.append((img, tgt)); size += img.numel() + tgt.numel(); yield img, tgt
    if CACHE_BYTES + size < mem_limit() * .25: CACHE[id(c)] = out; CACHE_BYTES += size  # only when it fits comfortably in the container

def mem_limit():  # bytes the container may use: the cgroup limit, else the machine's RAM
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(f).read_text().strip()
            if v.isdigit() and int(v) < 1 << 50: return int(v)
        except OSError: pass
    try: return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError): return 8 << 30

CDEC = ENC = None  # the compiled decoder and encoder, set by main()
def eval_forward(img):  # logits (float32) and the normalised input of a batch, through the compiled graphs: a short last batch is padded with copies of its first tile and cut again, so there is one shape and no recompiles
    n = len(img)
    if n < A.batch_size: img = torch.cat([img, img[:1].expand(A.batch_size - n, *img.shape[1:])])
    xn = normalise(upsample(img.to(dev)))
    with torch.autocast(dev.type, torch.bfloat16): lg = CDEC(encode(ENC, xn).to(torch.bfloat16), (S, S), xn)
    return lg[:n].float(), xn[:n]

@torch.no_grad()
def validate(dec, vit, c):  # batches of --batch-size, not larger: a 64-tile eager batch at 512 px thrashed the memory of a Mac and gains nothing elsewhere
    global SHARED
    dec.eval(); crit_sum, n, inter, union, sp, st = 0., 0, torch.zeros(3), torch.zeros(3), torch.zeros(3), torch.zeros(3)  # interior, border, third
    parts_sum = torch.zeros(3)
    pq_n = min(len(c.idx), A.pq_tiles or len(c.idx)); t_val = time.time()
    if getattr(validate, "probs", None) is None or len(validate.probs) != pq_n: validate.probs = shared_array("f", np.float32, (pq_n, NCH, S, S))
    SHARED = validate.probs; pool = Pool(A.procs); jobs = []  # the panoptic quality of a batch runs on the CPU workers while the GPU does the next one
    for img, tgt in batches(c):
        t = tgt.to(dev).float() / 255; lg, _ = eval_forward(img); k = min(len(t), pq_n - n)
        if k > 0:  # batches follow c.idx in order, so this batch is c.idx[n:n+len(t)]
            rows = c.rows[[int(i) for i in c.idx[n:n + k]]]; SHARED[n:n + k] = torch.sigmoid(lg[:k]).cpu().numpy()
            jobs.append(pool.map_async(pq_job_shared, [(n + j, lab, (tx, ty), TH) for j, (lab, tx, ty) in enumerate(zip(rows["labels"], rows["tile_x"], rows["tile_y"]))], chunksize=4))
        crit_sum += crit(lg, t).item() * len(t); parts_sum += crit.parts(lg, t).cpu() * len(t); n += len(t)
        pr, tb = (lg[:, :3] > 0).float(), (t[:, :3] > .5).float()  # sigmoid > .5; soft targets count where they are > .5
        if NCH == 4:  # the vectors: "iou" is the share of building pixels whose predicted vector is within 45 degrees of the target, "f1" its mean cosine
            v, q = t[:, 2:4] * 2 - 1, torch.sigmoid(lg[:, 2:4]) * 2 - 1; inside = v.square().sum(1) > .25
            cos = (v * q).sum(1) / q.square().sum(1).sqrt().clamp(min=1e-6)
            pr[:, 2], tb[:, 2] = ((cos > .7071) & inside).float(), inside.float()
        inter += (pr * tb).sum((0, 2, 3)).cpu(); union += ((pr + tb) > 0).float().sum((0, 2, 3)).cpu(); sp += pr.sum((0, 2, 3)).cpu(); st += tb.sum((0, 2, 3)).cpu()
    t1 = time.time(); pq_acc = np.sum([np.sum(j.get(), 0) for j in jobs], 0) if jobs else np.zeros(4); t_pq = time.time() - t1  # the wait for the workers after the last batch
    pool.close(); log(f"validation: {n} tiles in {time.time() - t_val:.0f}s, of which {t_pq:.0f}s waiting for the panoptic quality"); iou, f1 = inter / union.clamp(min=1), 2 * inter / (sp + st).clamp(min=1)
    m = {c_: {"iou": iou[i].item(), "f1": f1[i].item()} for i, c_ in enumerate(NAMES)}
    m["loss_parts"] = dict(zip(NAMES, (parts_sum / n).tolist()))  # before the lambdas
    m["timing"] = {"val_s": round(time.time() - t_val, 1), "pq_s": round(t_pq, 1)}
    m["panoptic"] = pq_summary(pq_acc, pq_n)
    return crit_sum / n, m

@torch.no_grad()
def sweep(dec, vit, c):
    """after training: coordinate descent over the postprocess thresholds on the validation tiles (the best checkpoint's probabilities, kept as uint8), to see how much of the PQ the
    thresholds, which were tuned for v1's maps, are costing. the winner is optimistic: it is picked on the same tiles it is scored on"""
    global SHARED
    dec.eval(); n = min(len(c.idx), A.pq_tiles or len(c.idx)); probs = SHARED = shared_array("B", np.uint8, (n, NCH, S, S)); got = 0
    for img, tgt in batches(c):
        k = min(len(tgt), n - got)
        if k <= 0: break
        lg, _ = eval_forward(img)
        probs[got:got + k] = np.rint(torch.sigmoid(lg[:k]).cpu().numpy() * 255); got += k
    rows = c.rows[[int(i) for i in c.idx[:n]]]; meta = list(zip(rows["labels"], zip(rows["tile_x"], rows["tile_y"])))
    with Pool(A.procs) as pool:
        def score(th): return pq_summary(np.sum(pool.map(pq_job_shared, [(i, *m, th) for i, m in enumerate(meta)], chunksize=4), 0), n)
        cur = {**SWEEP, **TH}; best = score(cur); log(f"sweep: start PQ {best['pq']:.4f} at {cur}"); trail = [{"th": dict(cur), **best}]
        for rnd in range(2):
            moved = False
            for name in SWEEP:
                for d in (-.2, -.1, -.05, .05, .1, .2):
                    whole = name in WHOLE  # counts, not probabilities: moved by a share of themselves
                    v = max(1, round(cur[name] * (1 + 2 * d))) if whole else round(min(max(cur[name] + d, .05), .95), 3)
                    if v == cur[name]: continue
                    r = score({**cur, name: v}); trail.append({"th": {**cur, name: v}, **r})
                    if r["pq"] > best["pq"] + 1e-4: best, cur, moved = r, {**cur, name: v}, True; log(f"sweep: {name}={v} -> PQ {r['pq']:.4f}")
            if not moved: break
    return cur, best, trail

def push():
    if not A.out_repo: return
    from huggingface_hub import HfApi
    api = HfApi(); api.create_repo(A.out_repo, private=True, exist_ok=True)  # private: the run may be on a private dataset; never touches existing files, only runs/<id>/
    api.upload_folder(repo_id=A.out_repo, folder_path=str(OUT), path_in_repo=f"runs/{A.run_id}", ignore_patterns=["*.log"], commit_message=f"run {A.run_id}")
    log(f"pushed to https://huggingface.co/{A.out_repo}/tree/main/runs/{A.run_id}")

def profile(tr, vit, dec, cdec, enc, crit, opt, aug):
    """what a training step costs on this machine and where: the exact step of main() on one reused batch (GPU + host launch, no loader) and on the real loader, each section timed
    with a sync after it, torch.profiler for the GPU busy fraction and the top kernels, and the eager validation forward. out/profile.json + out/profile_table.txt"""
    import collections
    res = {"gpu": torch.cuda.get_device_name(0), "nproc": os.cpu_count(), "procs": A.procs, "torch": torch.__version__, **host_stats()}
    try: res["cgroup_cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError: pass
    a = torch.zeros(1024, device=dev); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(5000): a.add_(1)  # asynchronous launches of tiny kernels: what the host can issue per second
    res["host_us_per_launch"] = round((time.time() - t0) / 5000 * 1e6, 2); torch.cuda.synchronize()
    t0 = time.time(); n_raster = 60
    for i in range(n_raster): tr[i]
    res["tile_ms_one_core"] = round((time.time() - t0) / n_raster * 1e3, 1)  # read + jpeg decode + target rasterisation of one tile, in this process
    sec = collections.defaultdict(float)
    def step(img, tgt, timed=False):
        T = time.time()
        def lap(n):
            nonlocal T
            if timed: torch.cuda.synchronize(); sec[n] += time.time() - T; T = time.time()
        t = tgt.to(dev, non_blocking=True).float() / 255; x = upsample(img.to(dev, non_blocking=True)); lap("h2d_upsample")
        if timed: x, t = aug.geo(x, t); lap("aug_crop_d4"); x = aug.photo(x); lap("aug_photo")
        else: x, t = aug(x, t)
        xn = normalise(x)
        with torch.autocast(dev.type, torch.bfloat16):
            f = encode(enc, xn).to(torch.bfloat16); lap("encoder"); lg = cdec(f, (S, S), xn); lap("decoder_fwd")
        loss = crit(lg.float(), t); lap("loss"); loss.backward(); lap("backward"); opt.step(); opt.zero_grad(set_to_none=True); lap("optimizer")
    ld = loader(tr, A.batch_size, True); it = iter(ld); img, tgt = next(it); dec.train()
    t0 = time.time()
    for _ in range(25): step(img, tgt)
    torch.cuda.synchronize(); res["warmup_25_steps_s"] = round(time.time() - t0, 1); log("profile: warm")
    n = 60; t0 = time.time()
    for _ in range(n): step(img, tgt)
    torch.cuda.synchronize(); w = time.time() - t0; res["reused_batch"] = {"samples_per_s": round(n * len(img) / w, 1), "ms_per_step": round(w / n * 1e3, 1)}; log(f"profile: reused batch {res['reused_batch']}")
    n = 30
    for _ in range(n): step(img, tgt, True)
    tot = sum(sec.values()); res["sections_ms_per_step"] = {k: round(v / n * 1e3, 1) for k, v in sec.items()}; res["sections_ms_per_step"]["sum_synced"] = round(tot / n * 1e3, 1); log(f"profile: sections {res['sections_ms_per_step']}")
    import torch.profiler as tp
    torch.cuda.synchronize(); n = 8; t0 = time.time()
    with tp.profile(activities=[tp.ProfilerActivity.CPU, tp.ProfilerActivity.CUDA]) as prof:
        for _ in range(n): step(img, tgt)
        torch.cuda.synchronize()
    wall = time.time() - t0; ka = prof.key_averages(); key = "self_device_time_total" if hasattr(ka[0], "self_device_time_total") else "self_cuda_time_total"
    busy = sum(getattr(e, key) for e in ka) / 1e6
    res["profiler"] = {"gpu_busy_s": round(busy, 3), "wall_s": round(wall, 3), "gpu_busy_frac": round(busy / wall, 3), "kernel_ms_per_step": round(busy / n * 1e3, 1)}
    (OUT / "profile_table.txt").write_text(ka.table(sort_by=key, row_limit=30, max_name_column_width=70)); log(f"profile: profiler {res['profiler']}")
    n = min(100, len(ld) - 30); t0, wait = None, 0.
    for i in range(n + 25):
        if i == 25: torch.cuda.synchronize(); t0, wait = time.time(), 0.
        tw = time.time(); img, tgt = next(it); wait += time.time() - tw if i >= 25 else 0.
        step(img, tgt)
    torch.cuda.synchronize(); w = time.time() - t0
    res["real_loader"] = {"samples_per_s": round(n * A.batch_size / w, 1), "ms_per_step": round(w / n * 1e3, 1), "data_wait_frac": round(wait / w, 3), "load1": round(os.getloadavg()[0], 1), **gpu_stats()}; log(f"profile: real loader {res['real_loader']}")
    dec.eval(); nv = 12
    with torch.no_grad():
        xn = normalise(upsample(img.to(dev))); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(nv):
            with torch.autocast(dev.type, torch.bfloat16): dec(encode(vit, xn).to(torch.bfloat16), (S, S), xn)
        torch.cuda.synchronize()
    res["eager_validation_tiles_per_s"] = round(nv * len(xn) / (time.time() - t0), 1)
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); log("profile: done\n" + json.dumps(res, indent=1))

def main():
    global crit, CDEC, ENC
    if dev.type == "cuda": torch.zeros(1, device=dev)  # fail now if cuda does not work on this machine, instead of finding out from a CPU-speed epoch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed); torch.cuda.manual_seed_all(A.seed)  # before the decoder is created: its initial weights, and the augmentation draws on the gpu
    (OUT / "config.json").write_text(json.dumps(vars(A), indent=1)); (OUT / "system.json").write_text(json.dumps(system_info(), indent=1))
    tr = load(A.train_split)
    try: va = load(A.val_split)
    except (ValueError, KeyError) as e:  # datasets raises ValueError for an unknown split
        log(f"no '{A.val_split}' split ({str(e)[:80]}); holding out {A.val_frac:.0%} of train")
        perm = np.random.RandomState(0).permutation(len(tr)); k = max(1, int(len(tr) * A.val_frac)); va, tr.idx = Tiles(tr.ds, np.sort(perm[:k])), perm[k:]
    vit = load_vit()
    dec = Decoder(out=NCH, image_skips=not A.no_image_skips).to(dev)  # NCHW: channels_last was 20% slower for this decoder (its 16-64 channel convs)
    crit = Soft3ChLoss(A.lambda_interior, A.lambda_border, A.lambda_contact, third=A.third).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=A.lr, weight_decay=1e-4, fused=dev.type == "cuda")
    enc, cdec = torch.compile(vit), torch.compile(dec); ENC, CDEC = enc, cdec  # eval_forward uses them too, on padded batches
    aug = make_aug()
    if A.profile: return profile(tr, vit, dec, cdec, enc, crit, opt, aug)
    log(f"training: {len(tr)} train / {len(va)} val, params {sum(p.numel() for p in dec.parameters()) / 1e6:.2f}M")
    start, hist, best, ep_times = 0, {"train_loss": [], "val_loss": [], "val_pq": [], "samples_per_s": []}, float("inf"), []
    if A.resume:
        ck = torch.load(OUT / "resume.pt", map_location=dev); dec.load_state_dict(ck["dec"]); opt.load_state_dict(ck["opt"]); start = ck["epoch"]
        hist = json.loads((OUT / "loss_history.json").read_text()); best = min(hist["val_loss"])
        torch.manual_seed(A.seed + start); torch.cuda.manual_seed_all(A.seed + start)  # not the draws of an uninterrupted run, but fresh ones for the epochs still to run
        log(f"resumed after epoch {start}")
    seed = A.seed + start; train_loader = loader(tr, A.batch_size, True, seed)
    for ep in range(start, A.epochs):
        dec.train(); opt.zero_grad(set_to_none=True); t0, tot, nb, seen = time.time(), 0., 0, 0
        ep_wait, win_t, win_wait = 0., time.time(), 0.
        try:
            it = iter(train_loader)
            while True:
                tw = time.time()
                try: img, tgt = next(it)
                except StopIteration: break
                ep_wait += time.time() - tw; win_wait += time.time() - tw  # time the main process waited for the loader: if it is a large part of a window, the CPUs are the limit
                t = tgt.to(dev, non_blocking=True).float() / 255
                x, t = aug(upsample(img.to(dev, non_blocking=True)), t)
                xn = normalise(x)
                with torch.autocast(dev.type, torch.bfloat16): lg = cdec(encode(enc, xn).to(torch.bfloat16), (S, S), xn)
                loss = crit(lg.float(), t); (loss / A.grad_accum).backward(); nb += 1; seen += len(t); tot += loss.detach()
                if nb % A.grad_accum == 0: opt.step(); opt.zero_grad(set_to_none=True)
                if nb % 50 == 0:
                    lv, now = loss.item(), time.time(); w = now - win_t  # .item() waits for the GPU, so the window includes all of its work
                    window_sps = 50 * len(t) / w; log(f"  ep{ep + 1} step {nb}  loss {lv:.4f}  {seen / (now - t0):.0f} samples/s")
                    if ep == start and nb == 150 and window_sps < A.min_sps: raise SlowHost(f"only {window_sps:.0f} samples/s at step 150 (expected at least {A.min_sps:.0f}): this machine is too slow")
                    perf(kind="train", epoch=ep + 1, step=nb, loss=round(lv, 4), samples_per_s=round(window_sps, 1), window_s=round(w, 2), data_wait_frac=round(win_wait / w, 3), **gpu_stats(), **host_stats())
                    win_t, win_wait = now, 0.
        except RuntimeError as e:  # a loader worker died (it happened once, in a segfault, at the end of an epoch on a rented machine): end this epoch early with fresh workers, don't lose the run
            if "DataLoader worker" not in str(e) or nb == 0: raise
            log(f"loader worker crashed after {nb} steps ({str(e)[:120]}); ending epoch {ep + 1} early with new workers"); train_loader = loader(tr, A.batch_size, True, seed); opt.zero_grad(set_to_none=True)
        if dev.type == "cuda": torch.cuda.synchronize()
        sps = seen / (time.time() - t0); train_s = time.time() - t0
        try: vl, m = validate(dec, vit, va)
        except RuntimeError as e:
            if "DataLoader worker" not in str(e): raise
            log(f"loader worker crashed in validation ({str(e)[:120]}); trying once more"); vl, m = validate(dec, vit, va)
        tl = (tot / max(nb, 1)).item()
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["val_pq"].append(m["panoptic"]["pq"]); hist["samples_per_s"].append(sps); ep_times.append(time.time() - t0)
        log(f"epoch {ep + 1}/{A.epochs}  train {tl:.4f}  val {vl:.4f}  {sps:.0f} samples/s  " + "  ".join(f"{k} iou {v['iou']:.3f}" for k, v in m.items() if k not in ("panoptic", "loss_parts", "timing")) + f"  PQ {m['panoptic']['pq']:.3f} (SQ {m['panoptic']['sq']:.3f} RQ {m['panoptic']['rq']:.3f})")
        perf(kind="epoch", epoch=ep + 1, train_s=round(train_s, 1), data_wait_s=round(ep_wait, 1), steps=nb, train_samples_per_s=round(sps, 1), val_loss=round(vl, 4), pq=round(m["panoptic"]["pq"], 4), **m["timing"], **host_stats())
        torch.save(dec.state_dict(), OUT / "dinov3_decoder_last.pt")  # bare decoder state dict, the format of the Hub checkpoint
        torch.save(dec.state_dict(), OUT / f"epoch{ep + 1}.pt")  # every epoch is kept: the best loss is not the best PQ
        if vl < best:
            best = vl; torch.save(dec.state_dict(), OUT / "dinov3_decoder_best.pt")
            (OUT / "metrics.json").write_text(json.dumps({"epoch": ep + 1, "val_loss": vl, **m}, indent=1))
        (OUT / "loss_history.json").write_text(json.dumps(hist, indent=1))
        torch.save({"dec": dec.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1}, OUT / "resume.pt")  # the history is in loss_history.json
        log(f"saved epoch {ep + 1}")  # train.py copies the results off the machine when it sees this
        if A.max_minutes and (time.time() - t_start) / 60 + max(ep_times) / 60 > A.max_minutes: log("time budget reached, stopping"); break
    try:
        ts = time.time(); dec.load_state_dict(torch.load(OUT / "dinov3_decoder_best.pt", map_location=dev)); th, r, trail = sweep(dec, vit, va); perf(kind="sweep", s=round(time.time() - ts, 1), evals=len(trail), pq=round(r["pq"], 4))
        mj = json.loads((OUT / "metrics.json").read_text()); mj["panoptic_tuned"] = {"thresholds": th, **r}; (OUT / "metrics.json").write_text(json.dumps(mj, indent=1))
        (OUT / "pq_sweep.json").write_text(json.dumps(trail, indent=1)); log(f"sweep: PQ {mj['panoptic']['pq']:.4f} at the defaults -> {r['pq']:.4f} at {th}")
    except Exception: traceback.print_exc(); log("sweep failed, continuing to the push")
    push()

if __name__ == "__main__":
    try: main()
    except SlowHost as e: log(e); sys.exit(EXIT_SLOW_HOST)
    except BaseException:
        traceback.print_exc()
        try: push()  # keep whatever was trained before the failure
        except Exception as e: log(f"push after failure also failed: {e}")
        sys.exit(1)

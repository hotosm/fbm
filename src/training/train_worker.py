# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch", "torchvision", "transformers>=4.56", "kornia", "datasets", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "pillow", "rasterio"]
# ///
# runs ON the GPU VM (shipped and started by train.py, which also tears the VM down): trains the fixed asymmetric building segmenter on any HF dataset
# model + loss are LundAISociety's (branch lundai/feat/asymmetric-loss, run.py): frozen DINOv3-ViT-S taps blocks 2/5/8/11 -> trainable decoder -> 3 logits
# (interior seeds, building perimeter, contact dams) trained with the asymmetric 3-channel BCE+Dice loss on soft border/contact targets, constant-lr AdamW, defaults of train_asymmetric_contact.sh
# speed: every CPU job happens once, up front. images and the 3 target channels are computed from the `labels` geometry into uint8 memmaps on local disk (JPEGs are decoded
# on the GPU with nvJPEG), then training is GPU only: augmentation on the GPU (kornia + D4), bf16, torch.compile, SDPA (flash) attention
# the encoder is frozen but sees different pixels every step (augmentation), so it runs in the loop
# deviation from run.py, on purpose: it builds targets AFTER augmenting (per-instance erosion on the augmented mask, on the CPU). here they are built once, then crop/flip
# is applied to the 3 target channels, so a crop with scale s makes the perimeter 1/sqrt(s) (<=1.2x) px wide instead of 1 px. also: no gold-benchmark eval (needs polymetrics + the
# benchmark geojson), val loss + per-channel IoU/F1 at 0.5 instead; the noise strength and colour-jitter split are kornia approximations of the albumentations ones
import argparse
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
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
p.add_argument("--epochs", type=int, default=15); p.add_argument("--batch-size", type=int, default=32); p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--img-size", type=int, default=512); p.add_argument("--limit", type=int, default=0, help="first N rows per split (smoke test)")
p.add_argument("--pq-tiles", type=int, default=2000, help="panoptic quality is computed on the first N validation tiles (0 = all); the watershed is CPU work")
p.add_argument("--pq-thresh", nargs="*", default=[], metavar="NAME=VALUE", help="override thresholds of postprocess.py for the panoptic quality, e.g. CONTACT_THRESH=0.3 INTERIOR_THRESH=0.5")
p.add_argument("--lambda-interior", type=float, default=1.0); p.add_argument("--lambda-border", type=float, default=2.0); p.add_argument("--lambda-contact", type=float, default=4.0)
p.add_argument("--max-minutes", type=float, default=0, help="stop (and still save/push) after the epoch that would cross this; 0 = no limit")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--procs", type=int, default=os.cpu_count())
A = p.parse_args()
S, G, dev = A.img_size, A.img_size // 16, torch.device(A.device)
assert S % 16 == 0, "img-size must be divisible by the patch size 16"
WORK, OUT = Path(A.work), Path(A.out); WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()
def log(*a): print(f"[{time.time() - t_start:7.0f}s]", *a, flush=True)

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
    def __init__(s, dim=DIM, h=128, n=4, out=3):
        super().__init__()
        s.projections = nn.ModuleList(nn.Conv2d(dim, h, 1, bias=False) for _ in range(n))
        s.fusion_blocks = nn.ModuleList(ConvBlock(h, h) for _ in range(n))
        s.trunk = nn.Sequential(ConvBlock(h, h), ConvBlock(h, h))
        s.up1, s.up2, s.final_up, s.head = Up(h, 64), Up(64, 32), Up(32, 16), nn.Conv2d(16, out, 1)
        # the ViT only sees 16 px patches; the raw image joins at 1/4 and 1/2 of the output size (1/2 is the native tile resolution, so a skip at full size would add nothing)
        s.stem1 = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.GroupNorm(8, 16), nn.GELU())
        s.stem2 = nn.Sequential(nn.Conv2d(16, 32, 3, 2, 1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
        s.merge1, s.merge2 = ConvBlock(64 + 32, 64), ConvBlock(32 + 16, 32)
    def forward(s, feats, hw, img):  # feats: (B, 4, 384, g, g); img: (B, 3, H, W) normalised
        f = feats.unbind(1); y = s.fusion_blocks[0](s.projections[0](f[0]))
        for pr, bl, x in zip(s.projections[1:], s.fusion_blocks[1:], f[1:]): y = bl(y + pr(x))
        y = s.trunk(y); H, W = hw
        y = s.up1(y, (H // 4, W // 4))
        e1 = s.stem1(img); y = s.merge1(torch.cat([y, s.stem2(e1)], 1))
        y = s.up2(y, (H // 2, W // 2))
        y = s.merge2(torch.cat([y, e1], 1))
        return s.head(s.final_up(y, (H, W)))

class Soft3ChLoss(nn.Module):
    def __init__(s, li=1., lb=2., lc=4., smooth=1.):
        super().__init__(); s.li, s.lb, s.lc, s.smooth = li, lb, lc, smooth
    def soft(s, lg, t):  # t is a soft target (a tent: 1 on the outline, falling linearly to 0), so a prediction that is close still scores: BCE and dice on the soft values.
        # no pos_weight: it moves the BCE optimum for a target t from p = t to p = wt / (wt + 1 - t), which bends the tent (t = .5 -> .78 at w = 3.5); the sparsity is left to dice
        pr = torch.sigmoid(lg); bce = F.binary_cross_entropy_with_logits(lg, t)
        return bce + 1 - (2 * (pr * t).sum((0, 2, 3)) + s.smooth) / (pr.sum((0, 2, 3)) + t.sum((0, 2, 3)) + s.smooth)
    def parts(s, lg, t):  # the three channel losses before the lambdas, to see their magnitudes
        return torch.cat([s.soft(lg[:, k:k + 1], t[:, k:k + 1]).reshape(1) for k in range(3)])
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
    interior *= border < 1
    # contact: w = d1 + d2 is the width of the gap between the two nearest buildings at this pixel (0 for a shared wall, where d1 = d2 = the offset from the wall), m the offset from the
    # midline between their outlines. the target peaks on the midline, falls linearly with m to 0 at `reach` and then decays as a tail; a wide gap fades it out, linearly to 0 at `gap`
    with np.errstate(invalid="ignore"):  # pixels with fewer than two buildings nearby have inf here
        w, mid = d1 + d2, np.abs(d1 - d2) / 2
        contact = np.clip(1 - w / gap, 0, 1) * np.maximum(np.clip(1 - mid / reach, 0, 1), tail * np.exp(-(mid - reach) / reach))
    contact = np.where(np.isfinite(w), np.clip(contact, 0, 1), 0)
    return np.rint(np.stack([interior, border, contact]) * 255).astype(np.uint8)  # soft targets as 0..255

# ---- panoptic quality: the watershed of src/inference/postprocess.py (shipped next to this file) turns the 3 predicted maps into instances, which are matched to the label polygons
# (exact, not rasterised) at IoU > 0.5. recorded next to the pixel metrics, never used to pick the best epoch
SWEEP = {"INTERIOR_THRESH": .55, "CONTACT_THRESH": .35, "FOOTPRINT_INTERIOR": .28, "FOOTPRINT_BORDER": .30, "FOOTPRINT_CONTACT": .20}  # defaults of postprocess.py, the sweep's starting point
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
    for k, v in th.items(): setattr(postprocess, k, v)
    inst = instance_map(prob[0], prob[1], prob[2]); parts = {}
    for g, v in shapes(inst, mask=inst > 0): parts.setdefault(int(v), []).append(shapely.geometry.shape(g))
    pred, gt = [shapely.union_all(v) for v in parts.values()], pixel_polygons(labels, tile_xy)
    tree, used, tp, iou_sum = STRtree(gt), set(), 0, 0.
    for q in pred:
        for j in tree.query(q):
            if j in used: continue
            i = q.intersection(gt[j]).area; iou = i / (q.area + gt[j].area - i)
            if iou > .5: used.add(j); tp += 1; iou_sum += iou; break
    return tp, len(pred) - tp, len(gt) - tp, iou_sum

def decode_cpu(b):  # any format; tiffs through rasterio like scripts/asym_infer.py
    if b[:4] in (b"II*\x00", b"MM\x00*"):
        from rasterio.io import MemoryFile
        with MemoryFile(b) as m, m.open() as r: a = r.read()[:3].transpose(1, 2, 0)
    else:
        a = cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(a.astype(np.uint8), (S, S), interpolation=cv2.INTER_LINEAR)

def job(a):
    b, labels, tile_xy = a
    return (None if (b[:2] == b"\xff\xd8" and dev.type == "cuda") else decode_cpu(b)), rasterise(labels, tile_xy)  # JPEGs go to nvJPEG in the main process

def gpu_decode(bs):
    from torchvision.io import ImageReadMode, decode_jpeg
    out = decode_jpeg([torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in bs], device=dev, mode=ImageReadMode.RGB)
    return [F.interpolate(o[None].float(), size=(S, S), mode="bilinear", antialias=True, align_corners=False)[0].round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy() for o in out]

class Cache:  # N images + targets (+ features) as memmaps on local disk; `idx` picks the rows of this split out of them
    def __init__(s, name, n, idx=None):
        s.name, s.n, s.idx = name, n, np.arange(n) if idx is None else idx
        s.img = np.lib.format.open_memmap(WORK / f"{name}_img.npy", "w+", np.uint8, (n, S, S, 3)); s.tgt = np.lib.format.open_memmap(WORK / f"{name}_tgt.npy", "w+", np.uint8, (n, 3, S, S))

def build(split, take=None):
    from datasets import Image, load_dataset
    ds = load_dataset(A.dataset, split=split, revision=A.revision, cache_dir=str(WORK / "hf"))
    miss = [c for c in ("tile_x", "tile_y", "image", "labels") if c not in ds.column_names]
    if miss: sys.exit(f"columns {miss} not in dataset (it has {ds.column_names}): not the pipeline.layout format")
    ds = ds.cast_column("image", Image(decode=False))
    n = min(len(ds), A.limit) if A.limit else len(ds); c = Cache(split, n); c.rows = ds.select_columns(["tile_x", "tile_y", "labels"]); log(f"{split}: {n} rows, rasterising on {A.procs} procs")
    with Pool(A.procs) as pool:
        for i in range(0, n, 1024):
            rows = ds[i:min(i + 1024, n)]; imgs = [r["bytes"] for r in rows["image"]]
            res = pool.map(job, zip(imgs, rows["labels"], zip(rows["tile_x"], rows["tile_y"])), chunksize=8)
            todo = [j for j, (im, _) in enumerate(res) if im is None]
            dec = dict(zip(todo, [x for k in range(0, len(todo), 256) for x in gpu_decode([imgs[j] for j in todo[k:k + 256]])]))
            for j, (im, t) in enumerate(res): c.img[i + j], c.tgt[i + j] = (dec[j] if im is None else im), t
            if (i // 1024) % 10 == 0: log(f"  {split} {i + len(res)}/{n}")
    c.img.flush(); c.tgt.flush(); return c

def normalise(x_u8):  # (B,S,S,3) uint8 on device -> (B,3,S,S) float, imagenet-normalised
    x = x_u8.permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)) / torch.tensor(STD, device=dev).view(1, 3, 1, 1)

# ---- GPU augmentation: crop (kornia, image + targets together), D4, colour + noise (image only) ----
def make_aug():
    import kornia.augmentation as K
    geo = K.AugmentationSequential(K.RandomResizedCrop((S, S), scale=(.7, 1.), ratio=(1., 1.), p=1.), data_keys=["input", "mask"])
    photo = K.AugmentationSequential(K.ColorJitter(.15, .15, 0., 0., p=.3), K.ColorJitter(.1, .1, .1, .03, p=.3), K.RandomGaussianNoise(std=.03, p=.2), data_keys=["input"])
    def d4(x, y):  # one of the 8 symmetries per sample
        k = torch.randint(0, 8, (len(x),), device=x.device); x, y = x.clone(), y.clone()
        for v in range(8):
            m = k == v
            if not m.any(): continue
            a, b = x[m], y[m]
            if v & 4: a, b = a.flip(-1), b.flip(-1)
            x[m], y[m] = torch.rot90(a, v & 3, (-2, -1)), torch.rot90(b, v & 3, (-2, -1))
        return x, y
    def aug(x, y):  # x in [0,1]
        x, y = geo(x, y); x, y = d4(x, y.float()); return photo(x), y
    return aug

def batches(c, bs, shuffle):  # background thread: sorted fancy-indexing of the memmaps -> pinned tensors
    q = queue.Queue(4); order = np.random.permutation(c.idx) if shuffle else c.idx
    stop = len(order) - len(order) % bs if shuffle else len(order)  # train drops the ragged tail so the compiled graph keeps one shape
    def put(a): return torch.from_numpy(np.ascontiguousarray(a)).pin_memory() if dev.type == "cuda" else torch.from_numpy(np.ascontiguousarray(a))
    def run():
        for i in range(0, stop, bs):
            ix = np.sort(order[i:i + bs])
            q.put((put(c.tgt[ix]), put(c.img[ix])))
        q.put(None)
    threading.Thread(target=run, daemon=True).start()
    while (b := q.get()) is not None: yield b

@torch.no_grad()
def validate(dec, vit, c):
    dec.eval(); crit_sum, n, inter, union, sp, st = 0., 0, torch.zeros(3), torch.zeros(3), torch.zeros(3), torch.zeros(3)
    parts_sum = torch.zeros(3)
    pq_n = min(len(c.idx), A.pq_tiles or len(c.idx)); pq_acc, pool = np.zeros(4), Pool(A.procs)
    for tgt, img in batches(c, 64, False):
        t, xn = tgt.to(dev).float() / 255, normalise(img.to(dev))
        with torch.autocast(dev.type, torch.bfloat16): lg = dec(encode(vit, xn).to(torch.bfloat16), (S, S), xn)
        lg = lg.float(); k = min(len(t), pq_n - n)
        if k > 0:  # batches follow c.idx in order, so this batch is c.idx[n:n+len(t)]
            rows = c.rows[[int(i) for i in c.idx[n:n + k]]]; probs = torch.sigmoid(lg[:k]).cpu().numpy()
            pq_acc += np.sum(pool.map(pq_job, [(*a, TH) for a in zip(probs, rows["labels"], zip(rows["tile_x"], rows["tile_y"]))], chunksize=4), 0)
        crit_sum += crit(lg, t).item() * len(t); parts_sum += crit.parts(lg, t).cpu() * len(t); n += len(t)
        pr, tb = (lg > 0).float(), (t > .5).float()  # sigmoid > .5; soft targets count where they are > .5
        inter += (pr * tb).sum((0, 2, 3)).cpu(); union += ((pr + tb) > 0).float().sum((0, 2, 3)).cpu(); sp += pr.sum((0, 2, 3)).cpu(); st += tb.sum((0, 2, 3)).cpu()
    pool.close(); iou, f1 = inter / union.clamp(min=1), 2 * inter / (sp + st).clamp(min=1)
    m = {c_: {"iou": iou[i].item(), "f1": f1[i].item()} for i, c_ in enumerate(("interior", "border", "contact"))}
    m["loss_parts"] = dict(zip(("interior", "border", "contact"), (parts_sum / n).tolist()))  # before the lambdas
    m["panoptic"] = pq_summary(pq_acc, pq_n)
    return crit_sum / n, m

@torch.no_grad()
def sweep(dec, vit, c):
    """after training: coordinate descent over the postprocess thresholds on the validation tiles (the best checkpoint's probabilities, kept as uint8), to see how much of the PQ the
    thresholds, which were tuned for v1's maps, are costing. the winner is optimistic: it is picked on the same tiles it is scored on"""
    dec.eval(); n = min(len(c.idx), A.pq_tiles or len(c.idx)); probs, got = np.zeros((n, 3, S, S), np.uint8), 0
    for tgt, img in batches(c, 64, False):
        k = min(len(tgt), n - got)
        if k <= 0: break
        xn = normalise(img.to(dev))
        with torch.autocast(dev.type, torch.bfloat16): lg = dec(encode(vit, xn).to(torch.bfloat16), (S, S), xn)
        probs[got:got + k] = np.rint(torch.sigmoid(lg[:k].float()).cpu().numpy() * 255); got += k
    rows = c.rows[[int(i) for i in c.idx[:n]]]; meta = list(zip(rows["labels"], zip(rows["tile_x"], rows["tile_y"])))
    with Pool(A.procs) as pool:
        def score(th): return pq_summary(np.sum(pool.map(pq_job, [(p.astype(np.float32) / 255, *m, th) for p, m in zip(probs, meta)], chunksize=4), 0), n)
        cur = {**SWEEP, **TH}; best = score(cur); log(f"sweep: start PQ {best['pq']:.4f} at {cur}"); trail = [{"th": dict(cur), **best}]
        for rnd in range(2):
            moved = False
            for name in SWEEP:
                for d in (-.2, -.1, -.05, .05, .1, .2):
                    v = round(min(max(cur[name] + d, .05), .95), 3)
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

def main():
    global crit
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    (OUT / "config.json").write_text(json.dumps(vars(A), indent=1))
    tr = build(A.train_split)
    try: va = build(A.val_split)
    except (ValueError, KeyError) as e:  # datasets raises ValueError for an unknown split
        log(f"no '{A.val_split}' split ({str(e)[:80]}); holding out {A.val_frac:.0%} of train")
        perm = np.random.RandomState(0).permutation(tr.n); k = max(1, int(tr.n * A.val_frac)); va, tr.idx = Cache.__new__(Cache), perm[k:]
        va.__dict__.update(name="val", n=tr.n, idx=np.sort(perm[:k]), img=tr.img, tgt=tr.tgt, rows=tr.rows)
    vit = load_vit()
    dec = Decoder().to(dev).to(memory_format=torch.channels_last); crit = Soft3ChLoss(A.lambda_interior, A.lambda_border, A.lambda_contact).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=A.lr, weight_decay=1e-4)
    enc, cdec = torch.compile(vit), torch.compile(dec)  # eval uses the eager dec: ragged last batch, no recompiles
    aug = make_aug()
    log(f"training: {len(tr.idx)} train / {len(va.idx)} val, params {sum(p.numel() for p in dec.parameters()) / 1e6:.2f}M")
    hist, best, ep_times = {"train_loss": [], "val_loss": [], "val_pq": [], "samples_per_s": []}, float("inf"), []
    for ep in range(A.epochs):
        dec.train(); t0, tot, nb, seen = time.time(), 0., 0, 0
        for tgt, img in batches(tr, A.batch_size, True):
            t = tgt.to(dev, non_blocking=True).float() / 255
            x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            x, t = aug(x, t)
            xn = (x - torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)) / torch.tensor(STD, device=dev).view(1, 3, 1, 1)
            with torch.autocast(dev.type, torch.bfloat16): lg = cdec(encode(enc, xn).to(torch.bfloat16), (S, S), xn)
            loss = crit(lg.float(), t); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.detach(); nb += 1; seen += len(t)
            if nb % 50 == 0: log(f"  ep{ep + 1} step {nb}  loss {loss.item():.4f}  {seen / (time.time() - t0):.0f} samples/s")
        if dev.type == "cuda": torch.cuda.synchronize()
        sps = seen / (time.time() - t0); vl, m = validate(dec, vit, va); tl = (tot / max(nb, 1)).item()
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["val_pq"].append(m["panoptic"]["pq"]); hist["samples_per_s"].append(sps); ep_times.append(time.time() - t0)
        log(f"epoch {ep + 1}/{A.epochs}  train {tl:.4f}  val {vl:.4f}  {sps:.0f} samples/s  " + "  ".join(f"{k} iou {v['iou']:.3f}" for k, v in m.items() if k not in ("panoptic", "loss_parts")) + f"  PQ {m['panoptic']['pq']:.3f} (SQ {m['panoptic']['sq']:.3f} RQ {m['panoptic']['rq']:.3f})")
        torch.save(dec.state_dict(), OUT / "dinov3_decoder_last.pt")  # bare decoder state dict, the format of the Hub checkpoint
        if vl < best:
            best = vl; torch.save(dec.state_dict(), OUT / "dinov3_decoder_best.pt")
            (OUT / "metrics.json").write_text(json.dumps({"epoch": ep + 1, "val_loss": vl, **m}, indent=1))
        (OUT / "loss_history.json").write_text(json.dumps(hist, indent=1))
        if A.max_minutes and (time.time() - t_start) / 60 + max(ep_times) / 60 > A.max_minutes: log("time budget reached, stopping"); break
    try:
        dec.load_state_dict(torch.load(OUT / "dinov3_decoder_best.pt", map_location=dev)); th, r, trail = sweep(dec, vit, va)
        mj = json.loads((OUT / "metrics.json").read_text()); mj["panoptic_tuned"] = {"thresholds": th, **r}; (OUT / "metrics.json").write_text(json.dumps(mj, indent=1))
        (OUT / "pq_sweep.json").write_text(json.dumps(trail, indent=1)); log(f"sweep: PQ {mj['panoptic']['pq']:.4f} at the defaults -> {r['pq']:.4f} at {th}")
    except Exception: traceback.print_exc(); log("sweep failed, continuing to the push")
    push()

if __name__ == "__main__":
    try: main()
    except BaseException:
        traceback.print_exc()
        try: push()  # keep whatever was trained before the failure
        except Exception as e: log(f"push after failure also failed: {e}")
        sys.exit(1)

"""Train the 2D part detector on the synthetic dataset.

All images are held in memory and augmented on the GPU. The checkpoint with the
best validation mAP@0.5:0.95 is kept and exported to ONNX.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pose6d import cad, detection_data, detection_metrics, detector  # noqa: E402

MIN_KEPT_AREA = 0.3


def pack_labels(records):
    """Fixed-size arrays of boxes (N, 8, 4), classes and ignore flags."""
    boxes = np.zeros((len(records), 8, 4), np.float32)
    classes = np.full((len(records), 8), -1, np.int64)
    ignore = np.zeros((len(records), 8), bool)
    for i, record in enumerate(records):
        entries = [(o, False) for o in record["objects"]]
        entries += [(o, True) for o in record["ignored"]]
        for k, (entry, skipped) in enumerate(entries):
            boxes[i, k] = detection_data.edge_box(entry["bbox"])
            classes[i, k] = cad.CLASS_IDS[entry["name"]] - 1
            ignore[i, k] = skipped
    return torch.from_numpy(boxes), torch.from_numpy(classes), torch.from_numpy(ignore)


def augment(images, boxes, classes, ignore, generator):
    """Random scale, shift, flips and photometric jitter on a GPU batch."""
    n, _, height, width = images.shape
    device = images.device

    def uniform(low, high, *shape):
        return low + (high - low) * torch.rand(*shape, device=device, generator=generator)

    scale = torch.exp(uniform(math.log(0.7), math.log(1.35), n))
    flip = torch.where(uniform(0, 1, n, 2) < 0.5, -1.0, 1.0)
    shift = uniform(-0.2, 0.2, n, 2)  # in normalized [-1, 1] coordinates
    # Forward map in normalized coordinates: q = scale * flip * p + shift.
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = flip[:, 0] / scale
    theta[:, 1, 1] = flip[:, 1] / scale
    theta[:, 0, 2] = -shift[:, 0] * flip[:, 0] / scale
    theta[:, 1, 2] = -shift[:, 1] * flip[:, 1] / scale
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images - 0.45, grid, align_corners=False) + 0.45

    size = torch.tensor([width, height], device=device, dtype=torch.float32)
    corners = boxes.view(n, -1, 2, 2) / size * 2 - 1
    corners = corners * (scale[:, None] * flip)[:, None, None] + shift[:, None, None]
    corners = (corners + 1) / 2 * size
    low, high = corners.amin(2), corners.amax(2)
    area = (high - low).prod(-1)
    low, high = low.clamp(min=0).minimum(size), high.clamp(min=0).minimum(size)
    kept = (high - low).clamp(min=0).prod(-1)
    moved = torch.cat([low, high], -1)
    # Boxes mostly cut away become ignore regions, fully cut ones disappear.
    ignore = ignore | (kept < MIN_KEPT_AREA * area)
    classes = torch.where((kept > 4) & (high - low > 2).all(-1), classes, -1)

    images = images * uniform(0.75, 1.25, n, 3, 1, 1)
    gray = images.mean(1, keepdim=True)
    images = gray + (images - gray) * uniform(0.5, 1.4, n, 1, 1, 1)
    mean = images.mean((1, 2, 3), keepdim=True)
    images = mean + (images - mean) * uniform(0.75, 1.3, n, 1, 1, 1)
    images = images.clamp(0, 1) ** torch.exp(uniform(-0.3, 0.3, n, 1, 1, 1))
    blurred = F.avg_pool2d(images, 3, 1, 1, count_include_pad=False)
    images = torch.where(uniform(0, 1, n, 1, 1, 1) < 0.2, blurred, images)
    noise = torch.randn(images.shape, device=device, generator=generator)
    images = images + noise * uniform(0, 0.02, n, 1, 1, 1)
    return images.clamp(0, 1), moved, classes, ignore


def build_targets(boxes, classes, ignore, shape):
    """Heatmap, negative-loss mask, box targets and box weights for a batch."""
    n, _, height, width = shape
    device = boxes.device
    stride = detector.STRIDE
    heatmap = torch.zeros(n, detector.NUM_CLASSES, height, width, device=device)
    valid = torch.ones_like(heatmap)
    target = torch.zeros(n, 4, height, width, device=device)
    weight = torch.zeros(n, 1, height, width, device=device)
    ys = (torch.arange(height, device=device) + 0.5) * stride
    xs = (torch.arange(width, device=device) + 0.5) * stride
    cpu_boxes, cpu_classes, cpu_ignore = boxes.cpu(), classes.cpu(), ignore.cpu()
    # Large objects first, so small ones overwrite their shared cells.
    areas = (cpu_boxes[..., 2:] - cpu_boxes[..., :2]).prod(-1)
    for i in range(n):
        for k in torch.argsort(-areas[i]).tolist():
            c = int(cpu_classes[i, k])
            if c < 0:
                continue
            x1, y1, x2, y2 = cpu_boxes[i, k].tolist()
            if cpu_ignore[i, k]:
                valid[i, c, int(y1 // stride):int(math.ceil(y2 / stride)),
                      int(x1 // stride):int(math.ceil(x2 / stride))] = 0
                continue
            w, h = x2 - x1, y2 - y1
            cx = min(int((x1 + x2) / 2 / stride), width - 1)
            cy = min(int((y1 + y2) / 2 / stride), height - 1)
            sigma = max(min(w, h) / stride / 10, 0.7)
            gx = torch.exp(-((torch.arange(width, device=device) - cx) ** 2) / (2 * sigma ** 2))
            gy = torch.exp(-((torch.arange(height, device=device) - cy) ** 2) / (2 * sigma ** 2))
            blob = gy[:, None] * gx[None]
            heatmap[i, c] = torch.maximum(heatmap[i, c], blob)
            region = blob > 0.3
            rows, cols = torch.nonzero(region, as_tuple=True)
            sides = torch.stack([xs[cols] - x1, ys[rows] - y1, x2 - xs[cols], y2 - ys[rows]])
            inside = (sides > 0).all(0)
            rows, cols, sides = rows[inside], cols[inside], sides[:, inside]
            target[i, :, rows, cols] = sides / stride
            weight[i, 0, rows, cols] = blob[rows, cols]
    return heatmap, valid, target, weight


def focal_loss(logits, heatmap, valid):
    """CenterNet penalty-reduced focal loss, normalized by the object count."""
    probability = torch.sigmoid(logits)
    positive = (heatmap == 1).float()
    positives = F.logsigmoid(logits) * (1 - probability) ** 2 * positive
    negatives = (F.logsigmoid(-logits) * probability ** 2 * (1 - heatmap) ** 4
                 * (1 - positive) * valid)
    return -(positives.sum() + negatives.sum()) / positive.sum().clamp(min=1)


def giou_loss(distances, target, weight):
    """Weighted generalized IoU loss of boxes sharing the same anchor point."""
    pl, pt, pr, pb = distances.unbind(1)
    tl, tt, tr, tb = target.unbind(1)
    inter = ((torch.minimum(pl, tl) + torch.minimum(pr, tr)).clamp(min=0)
             * (torch.minimum(pt, tt) + torch.minimum(pb, tb)).clamp(min=0))
    union = (pl + pr) * (pt + pb) + (tl + tr) * (tt + tb) - inter
    hull = ((torch.maximum(pl, tl) + torch.maximum(pr, tr))
            * (torch.maximum(pt, tt) + torch.maximum(pb, tb)))
    giou = inter / union.clamp(min=1e-6) - (hull - union) / hull.clamp(min=1e-6)
    weight = weight[:, 0]
    return ((1 - giou) * weight).sum() / weight.sum().clamp(min=1e-6)


@torch.inference_mode()
def predict(model, images, device):
    detections = []
    for image in images:
        x = torch.from_numpy(detector.preprocess(image)).to(device)
        heatmap, distances = model(x)
        detections.append(detector.decode(heatmap[0].cpu().numpy(), distances[0].cpu().numpy()))
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "parts2d")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--onnx", type=Path, default=ROOT / "outputs" / "onnx" / "detector.onnx")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    images, records = detection_data.load_split(args.data / "train")
    val_images, val_records = detection_data.load_split(args.data / "val")
    images = torch.from_numpy(images).permute(0, 3, 1, 2)
    boxes, classes, ignore = pack_labels(records)
    print(f"train {len(records)} images, val {len(val_records)} images", flush=True)

    model = detector.Detector(pretrained=True).to(device)
    ema = copy.deepcopy(model).eval()
    backbone = [*model.stem.parameters(), *model.stages.parameters()]
    known = {id(p) for p in backbone}
    head = [p for p in model.parameters() if id(p) not in known]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr * 0.3},
                                   {"params": head, "lr": args.lr}], weight_decay=0.02)
    steps = len(records) // args.batch_size
    total, warmup = args.epochs * steps, 2 * steps

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    generator = torch.Generator(device).manual_seed(args.seed)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    best_path = args.checkpoints / "detector_best.pt"
    best, history, step, start = -1.0, [], 0, time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(records))
        sums = np.zeros(2)
        for b in range(steps):
            index = order[b * args.batch_size:(b + 1) * args.batch_size]
            x = images[index].to(device).float() / 255
            x, bx, cl, ig = augment(x, boxes[index].to(device), classes[index].to(device),
                                    ignore[index].to(device), generator)
            shape = (len(index), 4, x.shape[2] // detector.STRIDE, x.shape[3] // detector.STRIDE)
            heatmap, valid, target, weight = build_targets(bx, cl, ig, shape)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, distances = model(x)
            heat = focal_loss(logits.float(), heatmap, valid)
            box = giou_loss(distances.float(), target, weight)
            optimizer.zero_grad(set_to_none=True)
            (heat + 2.0 * box).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            step += 1
            sums += [heat.item(), box.item()]
            decay = min(0.998, step / (step + 50))
            with torch.no_grad():
                for average, value in zip(ema.state_dict().values(), model.state_dict().values()):
                    if average.dtype.is_floating_point:
                        average.lerp_(value, 1 - decay)
                    else:
                        average.copy_(value)

        entry = {"epoch": epoch, "heatmap_loss": sums[0] / steps, "box_loss": sums[1] / steps}
        if epoch % 5 == 0 or epoch == args.epochs:
            scores = detection_metrics.evaluate_ap(predict(ema, val_images, device), val_records)
            entry.update(val_map50=scores["map50"], val_map50_95=scores["map50_95"])
            if scores["map50_95"] > best:
                best = scores["map50_95"]
                torch.save({"model": ema.state_dict(), "epoch": epoch,
                            "val_map50": scores["map50"], "val_map50_95": best}, best_path)
        history.append(entry)
        print(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                       for k, v in entry.items())
              + f" time {time.perf_counter() - start:.0f}s", flush=True)

    (args.checkpoints / "history.json").write_text(json.dumps(history, indent=2))
    model = detector.load_checkpoint(best_path)
    detector.export_onnx(model, args.onnx)
    print(f"best val mAP@0.5:0.95 {best:.4f}; wrote {best_path} and {args.onnx}")


if __name__ == "__main__":
    main()

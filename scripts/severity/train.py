"""
Train one fold of one configuration.

    python scripts/severity/train.py --model severity --backbone resnet50 --size 448 \
        --sources hyperkvasir limuc --policy set --fold 0 --out runs/severity/set_shared/fold0

Writes to --out: config.json, last.pt (resume; removed at the end), best.pt, log.csv, and
predictions_{val,test}.npz for scripts/severity/evaluate.py. Rerun the same command to resume.
All models share this recipe. The best epoch is chosen on HyperKvasir validation macro-F1: over the
15 classes, or over the exact grades with --only.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from severity.data import ManifestDataset, MixedSampler, external_rows, only_finding, read_manifest, split_rows
from severity.labels import (CLASS15, CLASS15_MATRIX, CLASS15_NAMES, FINDING_SLICE, LABEL_SETS, LEAF_INDEX, ORDINAL,
                             is_exact, label_mask)
from severity.metrics import macro_f1
from severity.model import FlatModel, SeverityModel, set_loss
from severity.pop_ord import PopOrdLoss


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/severity/manifest.csv")
    ap.add_argument("--datasets", default="../dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--model", choices=["severity", "flat"], default="severity")
    ap.add_argument("--backbone", default="resnet50",
                    help="resnet50, convnext_tiny; with --model flat also a CGLE model, e.g. cgle, fusion_no_ca")
    ap.add_argument("--grade_head", choices=["ordinal", "nominal"], default="nominal")
    ap.add_argument("--uc_heads", choices=["shared", "per_source"], default="shared")
    ap.add_argument("--sources", nargs="+", default=["hyperkvasir"], choices=["hyperkvasir", "limuc", "gastrovision"])
    ap.add_argument("--policy", choices=["set", "drop", "force"], default="set")
    ap.add_argument("--loss", choices=["set", "pop_ord"], default="set",
                    help="pop_ord: comparison method from OCP-PLL, see severity/pop_ord.py")
    ap.add_argument("--only", choices=ORDINAL,
                    help="train and test on one graded finding, as OCP-PLL does: one model per clinical scale")
    ap.add_argument("--limuc_coarse", type=float, default=0.0,
                    help="share of LIMUC training patients whose grades are blurred to 0-1 / 2-3")
    ap.add_argument("--extra_ratio", type=float, default=0.5)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--raw_frames", action="store_true",
                    help="keep the green position box and borders, to measure how much models rely on them")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: keep this many images per part")
    ap.add_argument("--no_pretrained", action="store_true", help="smoke test: random weights")
    ap.add_argument("--external", action="store_true",
                    help="after training, also predict the reserved outside tests; only for final models")
    args = ap.parse_args()
    if args.model == "flat" and (args.sources != ["hyperkvasir"] or args.policy != "set"):
        ap.error("--model flat uses the original 15 classes: HyperKvasir only, no label policy")
    if args.model == "flat" and (args.loss != "set" or args.only):
        ap.error("--loss and --only need --model severity")
    if "hyperkvasir" not in args.sources:
        ap.error("--sources must include hyperkvasir")
    return args


def make_model(args):
    pretrained = not args.no_pretrained
    if args.model == "flat":
        return FlatModel(args.backbone, pretrained=pretrained)
    return SeverityModel(args.backbone, args.grade_head, args.uc_heads, pretrained=pretrained)


def loss_of(args, pop, logp, masks, class15, index):
    if pop is not None:
        return pop(logp, index)
    if args.model == "flat":
        masks = torch.nn.functional.one_hot(class15, len(CLASS15)).bool()
    return set_loss(logp, masks)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, index = [], []
    for x, _, _, sources, i in loader:
        with torch.autocast(device.type, enabled=amp):
            p = model(x.to(device, non_blocking=True), sources)
        probs.append(p.float().exp().cpu())
        index.append(i)
    return torch.cat(probs).numpy(), torch.cat(index).numpy()


def to_class15(args, probs):
    return probs if args.model == "flat" else probs @ CLASS15_MATRIX.numpy().T


def validation_score(args, rows):
    """probs -> macro-F1 used to choose the epoch, for predictions in the order of `rows`."""
    if not args.only:
        y = np.array([CLASS15_NAMES.index(r["class15"]) for r in rows])
        return lambda probs: float(macro_f1(y, to_class15(args, probs).argmax(1), len(CLASS15)))
    grades = FINDING_SLICE[args.only]
    exact = [i for i, r in enumerate(rows) if is_exact(r["label"])]
    y = np.array([LEAF_INDEX[LABEL_SETS[rows[i]["label"]][0]] - grades.start for i in exact])
    return lambda probs: float(macro_f1(y, probs[exact, grades].argmax(1), grades.stop - grades.start))


def save(state, path):
    """Write to a temporary file first, so an interruption cannot leave a broken checkpoint."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    config_path = os.path.join(args.out, "config.json")
    config = {k: v for k, v in vars(args).items() if k not in ("out", "workers", "external")}
    if os.path.exists(config_path):
        with open(config_path) as fh:
            if json.load(fh) != config:
                raise SystemExit(f"{args.out} holds a run with other settings; use another --out")
    else:
        with open(config_path, "w") as fh:
            json.dump(config, fh, indent=2)

    wanted = ["val", "test"] + (["external"] if args.external else [])
    if all(os.path.exists(os.path.join(args.out, f"predictions_{p}.npz")) for p in wanted):
        print(f"{args.out} is already finished")
        return

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    manifest = read_manifest(args.manifest)
    parts = split_rows(manifest, args.fold, tuple(args.sources), args.policy, args.limuc_coarse)
    # model selection and testing use HyperKvasir only, whatever the training sources
    parts["val"] = [r for r in parts["val"] if r["source"] == "hyperkvasir"]
    if args.external:
        parts["external"] = external_rows(manifest)
    n_extra = None
    if args.only:
        # as many extra images per epoch as the model for all findings sees, so that a
        # difference between the two does not come from the amount of LIMUC training
        n_extra = int(sum(r["source"] == "hyperkvasir" for r in parts["train"]) * args.extra_ratio)
        parts = {k: only_finding(v, args.only) for k, v in parts.items()}
    if args.limit:
        # a fresh generator per part: the same test images whatever the training sources
        parts = {k: [v[i] for i in np.random.default_rng(0).permutation(len(v))[:args.limit]] for k, v in parts.items()}
    print({k: len(v) for k, v in parts.items()}, "device", device, flush=True)

    sets = {k: ManifestDataset(v, args.datasets, args.size, k == "train", not args.raw_frames) for k, v in parts.items()}
    sampler = MixedSampler(parts["train"], args.extra_ratio, args.seed, n_extra)
    common = {"num_workers": args.workers, "pin_memory": amp}
    train_loader = DataLoader(sets["train"], args.batch, sampler=sampler, drop_last=True, **common)
    eval_loaders = {k: DataLoader(sets[k], args.batch * 2, **common) for k in parts if k != "train"}

    model = make_model(args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warm = max(1, min(len(train_loader), steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    pop = None
    if args.loss == "pop_ord":
        pop = PopOrdLoss(torch.stack([label_mask(r["label"]) for r in parts["train"]]).to(device))

    last, best = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    trained = os.path.join(args.out, "trained")  # training finished; only predictions may be missing
    start, best_f1 = 0, -1.0
    if os.path.exists(trained):
        start = args.epochs
    elif os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        if pop is not None:
            pop.load_state_dict(ck["pop"])
        start, best_f1 = ck["epoch"] + 1, ck["best_f1"]
        print(f"Resuming at epoch {start}", flush=True)

    score = validation_score(args, parts["val"])
    for epoch in range(start, args.epochs):
        torch.manual_seed(args.seed * 10_000 + epoch)  # same batches after a resume
        sampler.set_epoch(epoch)
        model.train()
        total, t0 = 0.0, time.time()
        for x, masks, class15, sources, index in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logp = model(x.to(device, non_blocking=True), sources)
            index = index.to(device)
            loss = loss_of(args, pop, logp, masks.to(device), class15.to(device), index)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if pop is not None:
                pop.update(logp.detach(), index)
            total += loss.item()
        if pop is not None:
            pop.end_of_epoch(epoch)
        f1 = score(predict(model, eval_loaders["val"], device, amp)[0])
        if f1 > best_f1:
            best_f1 = f1
            save({"model": model.state_dict(), "epoch": epoch, "val_f1": f1}, best)
        save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "pop": pop.state_dict() if pop is not None else None, "epoch": epoch, "best_f1": best_f1}, last)
        log = os.path.join(args.out, "log.csv")
        new = not os.path.exists(log)
        with open(log, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["epoch", "train_loss", "val_macro_f1", "seconds"])
            w.writerow([epoch, total / len(train_loader), f1, round(time.time() - t0, 1)])
        print(f"epoch {epoch}: loss {total / len(train_loader):.4f}  val macro-F1 {f1:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)

    open(trained, "w").close()
    if os.path.exists(last):
        os.remove(last)  # only needed to resume training
    ck = torch.load(best, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    for part in eval_loaders:
        probs, idx = predict(model, eval_loaders[part], device, amp)
        rows = [parts[part][i] for i in idx]
        np.savez(os.path.join(args.out, f"predictions_{part}.npz"), probs=probs,
                 path=[r["path"] for r in rows], label=[r["label"] for r in rows],
                 class15=[r["class15"] for r in rows], group=[r["group"] for r in rows],
                 source=[r["source"] for r in rows], kind=args.model, only=args.only or "")
    print(f"Best epoch {ck['epoch']} (val macro-F1 {ck['val_f1']:.4f}); predictions written to {args.out}")


if __name__ == "__main__":
    main()

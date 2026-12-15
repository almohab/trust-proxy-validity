"""Train one model and compute everything that does NOT need external labels:
ID validation/test predictions, ID proxies (calibration, corruption robustness, TRAX
factors, plausibility, AURC) and external-site logits (unlabelled inference).

CLI:
  python -m tpv.run --modality derm --data /kaggle/input/tpv-derm-data --out /kaggle/working/runs \
                    --runs all --shard 0/2 --gpu 0 --hours 11
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import metrics as M
from .corruptions import corrupt
from .data.datasets import ArrayDataset, build_transform, external_sites, load_external, load_source
from .models import create, model_input
from .utils import (Timer, code_tree_hash, design_runs, env_info, is_valid_done, load_study, parse_run_id,
                    read_json, set_seed, write_json)
from .data.splits import stratified_subset
from .xai.trax import summarise, trax_batch


def _arch(study, short):
    for a in study["architectures"]:
        if a["short"] == short:
            return a
    raise KeyError(short)


def _loader(ds, bs, shuffle, workers, drop_last=False, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=drop_last, generator=g, persistent_workers=workers > 0)


@torch.no_grad()
def predict(model, loader, input_size, device, amp):
    model.eval()
    outs, idxs = [], []
    for x, _, idx in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(model_input(model, x, input_size))
        outs.append(logits.float().cpu())
        idxs.append(idx)
    return torch.cat(outs).numpy(), torch.cat(idxs).numpy()


def train_model(model, train_loader, val_loader, val_labels, tcfg, mcfg, input_size, device, log_path, max_epochs=None):
    amp = tcfg["amp"] and device.type == "cuda"
    epochs = max_epochs or mcfg["max_epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    total = epochs * steps_per_epoch
    warm = tcfg["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(epochs):
        t = Timer()
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if tcfg.get("channels_last") and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(model_input(model, x, input_size)), y, label_smoothing=tcfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y); n += len(y)
        vlog, _ = predict(model, val_loader, input_size, device, amp)
        vauc = M.auroc(val_labels, M.probs(vlog)[:, 1])
        log.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "val_auroc": vauc, "seconds": t.elapsed()})
        pd.DataFrame(log).to_csv(log_path, index=False)
        if vauc > best + 1e-4:
            best, bad = vauc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= mcfg["patience"]:
                break
    if best_state is None:
        raise RuntimeError("validation AUROC was never finite (check that validation has both classes)")
    model.load_state_dict(best_state)
    return {"best_val_auroc": best, "epochs_run": len(log), "best_epoch": int(np.argmax([r["val_auroc"] for r in log]) + 1)}


def run_one(rid: str, data_dir: Path, out_root: Path, study: dict, device: torch.device,
            pretrained: bool = True, max_epochs: int | None = None, train_limit: int | None = None,
            xai_limit: int | None = None, corr_limit: int | None = None, ext_limit: int | None = None,
            workers: int | None = None) -> dict:
    info = parse_run_id(rid)
    mod = info["modality"]
    arch = _arch(study, info["arch"])
    tcfg, mcfg, pcfg = study["training"]["common"], study["training"][mod], study["proxies"]
    out = out_root / rid
    out.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    set_seed(info["seed"], tcfg["deterministic"])
    amp = tcfg["amp"] and device.type == "cuda"
    input_size, store = mcfg["input_size"], mcfg["store_size"]
    workers = tcfg["num_workers"] if workers is None else workers
    bs = arch.get("batch_size", tcfg["batch_size"])

    man, arr = load_source(data_dir)
    tr = man[man["split"] == "train"]
    if train_limit:
        tr = tr.sample(n=min(train_limit, len(tr)), random_state=info["seed"])
    va, te = man[man["split"] == "val"], man[man["split"] == "test"]
    ev_tf = build_transform(mod, info["aug"], False, input_size, store)
    ds_tr = ArrayDataset(arr, tr["idx"].to_numpy(), tr["label"].to_numpy(), build_transform(mod, info["aug"], True, input_size, store))
    ds_va = ArrayDataset(arr, va["idx"].to_numpy(), va["label"].to_numpy(), ev_tf)
    ds_te = ArrayDataset(arr, te["idx"].to_numpy(), te["label"].to_numpy(), ev_tf)
    ld_tr = _loader(ds_tr, bs, True, workers, drop_last=True, seed=info["seed"])
    ld_va = _loader(ds_va, bs * 2, False, workers)
    ld_te = _loader(ds_te, bs * 2, False, workers)

    model = create(arch, pretrained=pretrained, img_size=input_size).to(device)
    if tcfg.get("channels_last") and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    t_train = Timer()
    tr_info = train_model(model, ld_tr, ld_va, va["label"].to_numpy(), tcfg, mcfg, input_size, device,
                          out / "train_log.csv", max_epochs=max_epochs)
    tr_info["train_seconds"] = t_train.elapsed()
    model.eval()

    # ---- ID predictions, calibration, operating point
    t_pred = Timer()
    vlog, vidx = predict(model, ld_va, input_size, device, amp)
    tlog, tidx = predict(model, ld_te, input_size, device, amp)
    yv, yt = va.set_index("idx").loc[vidx, "label"].to_numpy(), te.set_index("idx").loc[tidx, "label"].to_numpy()
    T = M.fit_temperature(vlog, yv)
    thr = M.threshold_for_sensitivity(M.probs(vlog)[:, 1], yv, pcfg["sensitivity_target"])
    np.savez_compressed(out / "preds_val.npz", logits=vlog, idx=vidx)
    np.savez_compressed(out / "preds_test.npz", logits=tlog, idx=tidx)
    idm = M.all_metrics(tlog, yt, pcfg["calibration_bins"], 1.0, thr)
    idm_ts = M.all_metrics(tlog, yt, pcfg["calibration_bins"], T, None)
    proxies = {"id_auroc": idm["auroc"], "id_ece": idm["ece"], "id_ece_pos": idm["ece_pos"], "id_brier": idm["brier"],
               "id_nll": idm["nll"], "id_aurc": idm["aurc"], "id_accuracy": idm["accuracy"],
               "id_ece_ts": idm_ts["ece"], "id_brier_ts": idm_ts["brier"], "id_nll_ts": idm_ts["nll"],
               "temperature": T, "threshold_sens90": thr, "id_sens_at_thr": idm["sens_at_thr"], "id_spec_at_thr": idm["spec_at_thr"]}

    # ---- external logits (no labels exist here)
    ext_info = {}
    for site in external_sites(data_dir):
        em, earr = load_external(data_dir, site)
        em = em[em["keep"]]
        if ext_limit:
            em = em.iloc[:ext_limit]
        ld = _loader(ArrayDataset(earr, em["idx"].to_numpy(), None, ev_tf), bs * 2, False, workers)
        elog, eidx = predict(model, ld, input_size, device, amp)
        np.savez_compressed(out / f"preds_ext_{site}.npz", logits=elog, idx=eidx)
        ext_info[site] = int(len(eidx))
    t_pred = t_pred.elapsed()

    # ---- corruption robustness on the fixed subset
    t_cor = Timer()
    cidx = np.load(data_dir / "subsets/corruption.npy")
    if corr_limit:
        cidx = cidx[:corr_limit]
    ylab = man.set_index("idx").loc[cidx, "label"].to_numpy()
    base_arr = np.load(arr, mmap_mode="r")
    clean = torch.stack([ev_tf(np.array(base_arr[i])) for i in cidx])
    ccfg = pcfg["corruption"]
    fams = list(ccfg["families"]) + (list(ccfg["histo_extra"]) if mod == "histo" else [])   # primary proxy
    extra = list(ccfg.get("sensitivity_extra", {}).get(mod, []))                         # P5 sensitivity only

    @torch.no_grad()
    def _logits(xcpu):
        outl = []
        for i in range(0, len(xcpu), bs * 2):
            xb = xcpu[i:i + bs * 2].to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                outl.append(model(model_input(model, xb, input_size)).float().cpu())
        return torch.cat(outl).numpy()
    auc_clean = M.auroc(ylab, M.probs(_logits(clean))[:, 1])
    cor = {"clean": auc_clean}
    cache_dir = Path(os.environ.get("TPV_CACHE", "/tmp/tpv_cache")) / f"{mod}_corrupt_{len(cidx)}_{int(cidx.sum())}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for fam in fams + extra:
        for sev in range(1, ccfg["severities"] + 1):
            # corrupted images are quantised to uint8 and cached, so every model sees identical inputs
            cf = cache_dir / f"{fam}@{sev}.npy"
            if cf.exists():
                xu8 = torch.from_numpy(np.load(cf))
            else:
                xu8 = (corrupt(clean, fam, sev, cidx, mod) * 255).round().clamp(0, 255).to(torch.uint8)
                tmp = cf.with_suffix(f".{os.getpid()}.tmp.npy")
                np.save(tmp, xu8.numpy()); os.replace(tmp, cf)
            cor[f"{fam}@{sev}"] = M.auroc(ylab, M.probs(_logits(xu8.float() / 255))[:, 1])
    def _retained(families):
        v = [cor[f"{f}@{s}"] for f in families for s in range(1, ccfg["severities"] + 1)]
        return float(np.mean(v) / auc_clean) if auc_clean > 0 and v else float("nan")
    # primary proxy (unchanged): primary families only
    proxies["corruption_auroc_mean"] = float(np.mean([cor[f"{f}@{s}"] for f in fams for s in range(1, ccfg["severities"] + 1)]))
    proxies["corruption_retained_auroc"] = _retained(fams)
    # secondary (P5): v1 definition, widened non-augmentation set, every family on its own
    proxies["corruption_retained_auroc_nonaug_v1"] = _retained([f for f in fams if f not in ccfg["augmentation_overlap_v1"]])
    proxies["corruption_retained_auroc_nonaug"] = _retained([f for f in fams + extra if f not in ccfg["augmentation_overlap"]])
    proxies["corruption_retained_auroc_all_families"] = _retained(fams + extra)
    for f in fams + extra:
        proxies[f"corruption_retained_{f}"] = _retained([f])
    write_json(cor, out / "corruption.json")
    t_cor = t_cor.elapsed()

    # ---- TRAX factors, multiverse and plausibility on the fixed XAI subset
    t_xai = Timer()
    xidx = np.load(data_dir / "subsets/xai.npy")
    if xai_limit:
        xidx = xidx[:xai_limit]
    # v1.3: the multiverse and the v1-style secondary score use a fixed, label-stratified subset of the
    # XAI images (identical for every model); the primary factors, S16 and plausibility use all images.
    # The subset is processed first, so it forms the first n_sec entries of every per-image array.
    xlab = man.set_index("idx").loc[xidx, "label"].to_numpy()
    n_sec = int(min(pcfg.get("n_xai_secondary") or len(xidx), len(xidx)))
    if n_sec < len(xidx):
        pos = stratified_subset(xlab, n_sec, int(pcfg.get("secondary_subset_seed", 20261214)))
        n_sec = len(pos)
        rest = np.setdiff1d(np.arange(len(xidx)), pos)
        xidx = np.concatenate([xidx[pos], xidx[rest]])
    mask_path = data_dir / "arrays/source_masks.u8.npy"
    marr = np.load(mask_path, mmap_mode="r") if mask_path.exists() else None
    per = {}
    xb_size = 16
    bounds = [(i, min(i + xb_size, n_sec)) for i in range(0, n_sec, xb_size)] + \
             [(i, min(i + xb_size, len(xidx))) for i in range(n_sec, len(xidx), xb_size)]
    for i, j_end in bounds:
        ids = xidx[i:j_end]
        x01 = torch.stack([ev_tf(np.array(base_arr[j])) for j in ids]).to(device)
        H = x01.shape[-1]
        if marr is not None:
            mk = torch.from_numpy(np.stack([np.array(marr[j]) for j in ids])).float()[:, None]
            mk = (F.interpolate(mk, size=(H, H), mode="nearest")[:, 0] > 0.5).to(device)
        else:  # histology: the label is defined by the central 32x32 px of the 96 px patch
            mk = torch.zeros(len(ids), H, H, device=device, dtype=torch.bool)
            a, b = int(round(H * 32 / 96)), int(round(H * 64 / 96))
            mk[:, a:b, a:b] = True
        res = trax_batch(model, x01, ids, input_size, pcfg, masks=mk,
                         labels=man.set_index("idx").loc[ids, "label"].to_numpy(), full=(i < n_sec))
        for k, v in res.items():
            per.setdefault(k, []).append(np.asarray(v))
    per = {k: np.concatenate(v) for k, v in per.items()}
    np.savez_compressed(out / "xai_per_image.npz", idx=xidx, n_secondary=np.array(n_sec),
                        **{k.replace("/", "_"): v for k, v in per.items()})
    xs = summarise(per, pcfg)
    write_json(xs.pop("multiverse"), out / "xai_multiverse.json")
    proxies.update(xs)
    t_xai = t_xai.elapsed()

    # ---- checkpoint
    if study["checkpoints"]["save"]:
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
        torch.save(sd, out / "checkpoint_fp16.pt")

    gpu_peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    result = {"run_id": rid, **info, "arch_name": arch["name"], "family": arch["family"], "training": tr_info,
              "gpu_peak_gib": gpu_peak,
              "proxies": proxies, "external_n": ext_info,
              "timing": {"total": timer.elapsed(), "train": tr_info["train_seconds"], "predict": t_pred,
                         "corruption": t_cor, "xai": t_xai},
              "env": env_info(), "code_tree": code_tree_hash()["__tree__"],
              "limits": {"max_epochs": max_epochs, "train_limit": train_limit, "xai_limit": xai_limit,
                         "corr_limit": corr_limit, "ext_limit": ext_limit, "pretrained": pretrained}}
    write_json(result, out / "result.json")
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=["derm", "histo"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="design", help="'design' (uses design.json if present), 'all', or comma list of run ids")
    ap.add_argument("--design", default=None, help="path to design.json written by the pilot")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--hours", type=float, default=11.0, help="stop starting new runs after this many hours")
    ap.add_argument("--done-dirs", default="", help="comma list of earlier output dirs whose DONE runs are skipped")
    ap.add_argument("--pilot-csv", default=None, help="pilot_per_arch.csv: per-run time estimates for the time guard")
    ap.add_argument("--safety", type=float, default=1.3, help="multiplier on the per-run upper time estimate")
    ap.add_argument("--workers", type=int, default=None)
    # pilot / testing options
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--xai-limit", type=int, default=None)
    ap.add_argument("--corr-limit", type=int, default=None)
    ap.add_argument("--ext-limit", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args(argv)

    study = load_study()
    design = read_json(args.design) if args.design else None
    if args.runs in ("design", "all"):
        runs = design_runs(study, args.modality, design if args.runs == "design" else None)
    else:
        runs = args.runs.split(",")
    k, n = map(int, args.shard.split("/"))
    runs = runs[k::n]
    out = Path(args.out)
    done_dirs = [Path(d) for d in args.done_dirs.split(",") if d] + [out]
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    est = {}
    if args.pilot_csv and Path(args.pilot_csv).exists():
        pc = pd.read_csv(args.pilot_csv)
        est = {(r.modality, r.arch): r.hours_per_run_upper for r in pc.itertuples()}
    t0 = time.time()
    for rid in runs:
        if any(is_valid_done(d / rid) for d in done_dirs):
            continue
        info = parse_run_id(rid)
        need = est.get((info["modality"], info["arch"]), 0.0) * args.safety
        used = (time.time() - t0) / 3600
        if used + need > args.hours:
            print(f"time budget: {used:.2f} h used, next run needs ~{need:.2f} h; stopping before {rid}")
            continue   # a cheaper run later in the list may still fit
        print(f"[{time.strftime('%H:%M:%S')}] start {rid}", flush=True)
        for attempt in (1, 2):
            try:
                r = run_one(rid, Path(args.data), out, study, device, pretrained=not args.no_pretrained,
                            max_epochs=args.max_epochs, train_limit=args.train_limit, xai_limit=args.xai_limit,
                            corr_limit=args.corr_limit, ext_limit=args.ext_limit, workers=args.workers)
                print(f"  done {rid}: id_auroc={r['proxies']['id_auroc']:.4f} trax={r['proxies']['trax_screening']:.3f} "
                      f"time={r['timing']['total'] / 60:.1f} min", flush=True)
                break
            except Exception:
                (out / rid).mkdir(parents=True, exist_ok=True)
                (out / rid / f"ERROR_attempt{attempt}.txt").write_text(traceback.format_exc())
                print(f"  FAILED {rid} attempt {attempt}", flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

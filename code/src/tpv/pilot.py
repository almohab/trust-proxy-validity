"""GPU timing pilot and label-blind design decision.

  python -m tpv.pilot --out /kaggle/working/pilot [--derm-data D] [--histo-data H] [--budget-hours 110]

Measures, for every architecture: training throughput (AMP, configured batch size), inference
throughput, and the per-image cost of the full TRAX/multiverse evaluation. Projects the GPU-hours
of each design option in configs/study.yaml and writes design.json with the first option within budget.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .models import create, model_input
from .utils import arch_list, env_info, load_study, write_json
from .xai.trax import trax_batch

DEFAULT_COUNTS = {  # used when prepared data are not yet available (approximate)
    "derm": {"train": 6800, "val": 970, "test": 1940, "ext": 18946 + 2298},
    "histo": {"train": 30000, "val": 5000, "test": 10000, "ext": 20000},
}


def counts_from_data(data_dir: Path | None, mod: str) -> dict:
    if not data_dir or not (Path(data_dir) / "manifests/source.csv").exists():
        return DEFAULT_COUNTS[mod]
    man = pd.read_csv(Path(data_dir) / "manifests/source.csv")
    c = man["split"].value_counts().to_dict()
    ext = 0
    for f in (Path(data_dir) / "manifests").glob("ext_*.csv"):
        e = pd.read_csv(f)
        ext += int(e["keep"].sum())
    return {"train": c.get("train", 0), "val": c.get("val", 0), "test": c.get("test", 0), "ext": ext}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench_arch(arch, study, device, store_size, input_size, iters=20) -> dict:
    tcfg = study["training"]["common"]
    bs = arch.get("batch_size", tcfg["batch_size"])
    amp = device.type == "cuda"
    m = create(arch, pretrained=False, img_size=input_size).to(device)
    if device.type == "cuda":
        m = m.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    x = torch.rand(bs, 3, store_size if store_size < input_size else input_size, store_size if store_size < input_size else input_size, device=device)
    y = torch.randint(0, 2, (bs,), device=device)
    m.train()
    for i in range(iters + 3):
        if i == 3:
            sync(device); t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(m(model_input(m, x, input_size)), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    sync(device)
    train_ips = iters * bs / (time.perf_counter() - t0)
    m.eval()
    xb = torch.rand(bs * 2, *x.shape[1:], device=device)
    with torch.no_grad():
        for i in range(iters + 3):
            if i == 3:
                sync(device); t0 = time.perf_counter()
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                m(model_input(m, xb, input_size))
    sync(device)
    infer_ips = iters * bs * 2 / (time.perf_counter() - t0)
    # full TRAX + multiverse evaluation for one batch of 16 images
    x16 = torch.rand(16, *x.shape[1:], device=device)
    sync(device); t0 = time.perf_counter()
    trax_batch(m, x16, np.arange(16), input_size, study["proxies"], masks=torch.ones(16, x.shape[-1], x.shape[-1], device=device, dtype=torch.bool),
               labels=np.zeros(16, dtype=int))
    sync(device)
    xai_spi = (time.perf_counter() - t0) / 16
    del m, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"train_img_per_s": train_ips, "infer_img_per_s": infer_ips, "xai_s_per_img": xai_spi, "batch_size": bs}


def project(bench: dict, counts: dict, study: dict, mod: str, epochs_frac: float) -> float:
    mc, pc = study["training"][mod], study["proxies"]
    epochs = mc["max_epochs"] * epochs_frac
    n_corr_passes = pc["n_corruption"] * (1 + len(pc["corruption"]["families"]) * pc["corruption"]["severities"]
                                          + (pc["corruption"]["severities"] if mod == "histo" else 0))
    t = (epochs * counts["train"] / bench["train_img_per_s"]
         + (epochs + 1) * counts["val"] / bench["infer_img_per_s"]
         + (counts["test"] + counts["ext"]) / bench["infer_img_per_s"]
         + n_corr_passes / bench["infer_img_per_s"]
         + pc["n_xai"] * bench["xai_s_per_img"])
    return t * 1.15 / 3600   # 15% overhead for data loading, checkpointing, model creation


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--derm-data", default=None)
    ap.add_argument("--histo-data", default=None)
    ap.add_argument("--budget-hours", type=float, default=None)
    ap.add_argument("--n-gpus-parallel", type=int, default=None, help="GPUs used in parallel per session (Kaggle T4 x2 = 2)")
    ap.add_argument("--archs", default=None, help="comma list of short names (testing)")
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args(argv)
    study = load_study()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    archs = study["architectures"] if not a.archs else [x for x in study["architectures"] if x["short"] in a.archs.split(",")]
    res = {"env": env_info(), "bench": {}, "counts": {}}
    for mod in study["study"]["modalities"]:
        mc = study["training"][mod]
        res["counts"][mod] = counts_from_data(a.derm_data if mod == "derm" else a.histo_data, mod)
        res["bench"][mod] = {}
        for arch in archs:
            print(f"bench {mod} {arch['short']}", flush=True)
            res["bench"][mod][arch["short"]] = bench_arch(arch, study, device, mc["store_size"], mc["input_size"], a.iters)
    # projection per run, per design option (expected = 60% of max epochs; upper = 100%)
    rows = []
    for mod in study["study"]["modalities"]:
        for arch in archs:
            b = res["bench"][mod][arch["short"]]
            rows.append({"modality": mod, "arch": arch["short"], **b,
                         "hours_per_run_expected": project(b, res["counts"][mod], study, mod, 0.6),
                         "hours_per_run_upper": project(b, res["counts"][mod], study, mod, 1.0)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "pilot_per_arch.csv", index=False)
    budget = a.budget_hours or study["design_rule"]["budget_gpu_hours"]
    options = []
    for opt in study["design_rule"]["options_in_order"]:
        keep = {x["short"] for x in arch_list(study, opt["n_architectures"])}
        sub = df[df["arch"].isin(keep)]
        n_aug, n_seed = len(study["augmentations"]), len(opt["seeds"])
        exp = float(sub["hours_per_run_expected"].sum() * n_aug * n_seed)
        up = float(sub["hours_per_run_upper"].sum() * n_aug * n_seed)
        options.append({**opt, "gpu_hours_expected": exp, "gpu_hours_upper": up,
                        "n_configs_per_modality": len(keep) * n_aug, "n_runs_total": len(keep) * n_aug * n_seed * 2})
    chosen = next((o for o in options if o["gpu_hours_expected"] <= budget), options[-1])
    res["options"], res["budget_gpu_hours"] = options, budget
    res["design"] = {"name": chosen["name"], "n_architectures": chosen["n_architectures"], "seeds": chosen["seeds"]}
    res["note"] = ("GPU-hours are single-GPU hours. On Kaggle T4 x2 two workers run in parallel, so session hours are "
                   "about half, if the weekly quota is charged per session hour.")
    write_json(res, out / "pilot_timing.json")
    write_json(res["design"], out / "design.json")
    print(pd.DataFrame(options)[["name", "n_configs_per_modality", "n_runs_total", "gpu_hours_expected", "gpu_hours_upper"]].to_string(index=False))
    print("chosen design:", res["design"])


if __name__ == "__main__":
    main()

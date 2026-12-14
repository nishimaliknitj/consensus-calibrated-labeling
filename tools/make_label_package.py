#!/usr/bin/env python3
"""
make_label_package.py — run on the pod. Collects what auto_label.py needs on another computer:
  auto_label_pkg/weights/<teacher>.pt   (3 teachers, ~19 MB each)
  auto_label_pkg/package_info.json      teachers, PSO theta (calibrated), class names, tail flags
  auto_label_pkg/samples/{images,labels} a few val half-B chips with their manual labels (demo; never used by PSO)
  auto_label_pkg/auto_label.py + README_auto_label.md
and packs them into auto_label_pkg.tar.gz. CPU only, does not disturb a running training.
"""
import json
import random
import shutil
import tarfile
from pathlib import Path

ROOT = Path("/workspace/xview_o3plp_tgrs")
TEACHERS = ["B1_copy_paste", "B1_rfs", "B1_labeled_only"]
HERE = Path(__file__).resolve().parent


def main():
    import yaml
    out = ROOT / "auto_label_pkg"
    if out.exists():
        shutil.rmtree(out)
    (out / "weights").mkdir(parents=True); (out / "samples/images").mkdir(parents=True); (out / "samples/labels").mkdir(parents=True)
    for t in TEACHERS:
        shutil.copy2(ROOT / "runs" / t / "weights/best.pt", out / "weights" / f"{t}.pt")
    lab = ROOT / "data/labeled_chips"
    names = yaml.safe_load(open(lab / "dataset.yaml"))["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    tc = json.loads((lab / "split_info.json").read_text())["class_boxes"]["train"]
    tail = [tc.get(n, tc.get(str(i), 0)) < 500 for i, n in enumerate(names)]
    best = json.loads((ROOT / "data/pso_label_config/best_theta.json").read_text())["best"]["gt"]
    info = {"teachers": TEACHERS, "theta": best["theta"],
            "theta_names": ["w_B1CP", "w_RFS", "w_B1", "w_960", "wbf_iou", "t_head", "t_tail"],
            "names": names, "tail": tail,
            "note": "theta = PSO calibrated on val half A; label F1 0.680 vs manual on val half B"}
    (out / "package_info.json").write_text(json.dumps(info, indent=1))
    # demo chips: val half B (same split as pso_label_config, seed 0), with several objects incl. tail classes
    chips = sorted((lab / "images/val").glob("*.jpg"))
    rnd = random.Random(0); idx = list(range(len(chips))); rnd.shuffle(idx)
    half_b = [chips[i] for i in sorted(idx[len(idx) // 2:])]
    good = []
    for p in half_b:
        lines = [l for l in (lab / "labels/val" / f"{p.stem}.txt").read_text().splitlines() if l.strip()]
        n_tail = sum(tail[int(float(l.split()[0]))] for l in lines)
        if 10 <= len(lines) <= 80 and n_tail >= 1:
            good.append((n_tail, p))
    good.sort(key=lambda x: -x[0])
    for _, p in good[:8]:
        shutil.copy2(p, out / "samples/images" / p.name)
        shutil.copy2(lab / "labels/val" / f"{p.stem}.txt", out / "samples/labels" / f"{p.stem}.txt")
    for f in ("auto_label.py", "README_auto_label.md"):
        shutil.copy2(HERE / f, out / f)
    tgz = ROOT / "auto_label_pkg.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(out, arcname="auto_label_pkg")
    print(f"[done] {tgz}  ({tgz.stat().st_size / 1e6:.1f} MB): 3 teachers, theta {[round(v, 3) for v in best['theta']]}, "
          f"{min(8, len(good))} demo chips")


if __name__ == "__main__":
    main()

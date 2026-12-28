"""
Compara sem TTA e com flip TTA no AgeDB. Limiar escolhido no split train; teste medido com --final.

Uso:
  python eval_agedb.py pairs.npz            # só calibração (train) e comparação
  python eval_agedb.py pairs.npz --final    # mede o test uma vez com o limiar do train
"""

import argparse

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def scores(d, tta: bool):
    if tta:
        e0 = unit(d["emb0"] + d["emb0f"])
        e1 = unit(d["emb1"] + d["emb1f"])
    else:
        e0, e1 = d["emb0"], d["emb1"]
    s = (e0 * e1).sum(1)
    return np.where(d["miss"], -1.0, s)


def calibrate(s, y):
    grid = np.linspace(-0.2, 0.8, 1001)
    accs = np.array([((s >= t).astype(int) == y).mean() for t in grid])
    plateau = grid[accs >= accs.max() - 1e-9]
    return float(plateau.mean()), float(accs.max())


def report(s, y, thr, tag):
    pred = (s >= thr).astype(int)
    acc = (pred == y).mean()
    tpr = (pred[y == 1] == 1).mean()
    tnr = (pred[y == 0] == 0).mean()
    print(f"  {tag}: acerto={acc:.4f} TPR={tpr:.4f} TNR={tnr:.4f} (n={len(y)})")
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    d = np.load(args.pairs)
    split, y, gap = d["split"], d["label"], d["gap"]

    results = {}
    for tta in (False, True):
        name = "flip TTA" if tta else "sem TTA"
        s = scores(d, tta)
        tr = split == 0
        thr, acc_tr = calibrate(s[tr], y[tr])
        print(f"[{name}] train: limiar={thr:.3f} acerto={acc_tr:.4f}")
        results[name] = (s, thr)
        report(s[tr], y[tr], thr, "train")

    if args.final:
        print("TESTE (held-out por identidade, medido uma vez):")
        for name, (s, thr) in results.items():
            te = split == 1
            report(s[te], y[te], thr, f"{name}, limiar={thr:.3f}")
            hard = te & ((y == 0) | (gap >= 20))
            report(s[hard], y[hard], thr, f"{name}, só gap>=20 ou negativos")


if __name__ == "__main__":
    main()

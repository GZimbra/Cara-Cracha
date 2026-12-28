"""
Escolhe o limiar no conjunto de calibração (train) e mede o acerto no teste (test).

Uso:
  python eval_threshold.py <faces_dir> --split train          # só calibração
  python eval_threshold.py <faces_dir> --split train --final  # escolhe no train e mede no test (uma vez)

Regra de seleção do rosto-alvo por imagem: entre rostos com det >= 0.5, o mais próximo do centro
da imagem (o sujeito do LFW fica centralizado; maior área pegava gente de fundo).
Imagem sem rosto válido -> par conta como erro (predição "diferente").
"""

import argparse
from pathlib import Path

import numpy as np


def pair_scores(path: Path, min_det: float = 0.5):
    d = np.load(path)
    emb, det, owner = d["emb"], d["det"], d["owner"]
    cx, cy, W = d["cx"], d["cy"], d["W"]
    n_img = int(d["n_img"])
    label = d["label"].astype(int)

    best_idx = np.full(n_img, -1)
    best_dist = np.full(n_img, np.inf)
    for k in range(len(owner)):
        if det[k] < min_det:
            continue
        o = owner[k]
        half = W[k] / 2.0
        dist = np.hypot(cx[k] - half, cy[k] - half) / half  # normalizado pela metade da imagem
        if dist < best_dist[o]:
            best_dist[o] = dist
            best_idx[o] = k

    missing = best_idx < 0
    e0 = np.zeros((len(label), emb.shape[1]), np.float32)
    e1 = np.zeros_like(e0)
    idx0, idx1 = best_idx[0::2], best_idx[1::2]
    m = (idx0 >= 0) & (idx1 >= 0)
    e0[m] = emb[idx0[m]]
    e1[m] = emb[idx1[m]]
    s = (e0 * e1).sum(1)
    s = np.where(m, s, -1.0)
    return s, label, int((~m).sum())


def metrics(s, y, thr):
    pred = (s >= thr).astype(int)
    acc = (pred == y).mean()
    tpr = (pred[y == 1] == 1).mean()
    tnr = (pred[y == 0] == 0).mean()
    return acc, tpr, tnr


def calibrate(s, y):
    grid = np.linspace(-0.2, 0.8, 1001)
    accs = np.array([metrics(s, y, t)[0] for t in grid])
    plateau = grid[accs >= accs.max() - 1e-9]
    thr = float(plateau.mean())
    return thr, accs.max()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("faces_dir")
    ap.add_argument("--split", default="train")
    ap.add_argument("--final", action="store_true", help="mede o test com o limiar escolhido no train")
    args = ap.parse_args()
    d = Path(args.faces_dir)

    s_tr, y_tr, miss_tr = pair_scores(d / "train_faces.npz")
    thr, acc_tr = calibrate(s_tr, y_tr)
    print(f"Train (n={len(y_tr)}, sem rosto válido={miss_tr}): limiar={thr:.3f}, acerto={acc_tr:.4f}")
    a, tp, tn = metrics(s_tr, y_tr, thr)
    print(f"  TPR={tp:.4f} TNR={tn:.4f}")

    if args.final:
        s_te, y_te, miss_te = pair_scores(d / "test_faces.npz")
        a, tp, tn = metrics(s_te, y_te, thr)
        print(f"TEST held-out (n={len(y_te)}, sem rosto válido={miss_te}, limiar={thr:.3f}): acerto={a:.4f}, TPR={tp:.4f}, TNR={tn:.4f}")


if __name__ == "__main__":
    main()

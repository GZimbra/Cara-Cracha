"""
Mede o agrupamento completo (cluster_faces) em conjuntos de 6 fotos com ~6 pessoas, no AgeDB.

Cada conjunto: 6 pessoas (identidades distintas), 2 imagens por pessoa, cada imagem numa foto diferente,
e cada foto recebe rostos de pessoas distintas (cannot-link real). Escolhe o limiar de agrupamento
no split train e mede no test uma vez com --final.

Uso:
  python eval_groups.py groups.npz                 # varre limiares no train
  python eval_groups.py groups.npz --final         # mede no test com o limiar do train
  python eval_groups.py groups.npz --tta           # usa média (emb + flip) como embedding
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_match import Face, cluster_faces  # noqa: E402

N_PERSONS = 6
N_PHOTOS = 6


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def make_sets(d, split_id, n_sets, rng, tta):
    emb = unit(d["emb"] + d["emb_flip"]) if tta else d["emb"]
    ident, split, miss = d["ident"], d["split"], d["miss"]
    sets = []
    tries = 0
    while len(sets) < n_sets and tries < n_sets * 20:
        tries += 1
        idents = np.unique(ident[(split == split_id) & ~miss])
        chosen = rng.choice(idents, N_PERSONS, replace=False)
        faces, truth = [], []
        photo_of = []
        for pid, who in enumerate(chosen):
            rows = np.where((ident == who) & (split == split_id) & ~miss)[0]
            if len(rows) < 2:
                break
            rows = rng.choice(rows, 2, replace=False)
            ph = rng.choice(N_PHOTOS, 2, replace=False)  # duas fotos distintas
            for r, p in zip(rows, ph):
                faces.append(Face(image=f"foto{p}", index=0, bbox=[0, 0, 1, 1], det_score=1.0,
                                  embedding=emb[r].astype(np.float32)))
                truth.append(pid)
        if len(truth) != 2 * N_PERSONS:
            continue
        sets.append((faces, truth))
    return sets


def evaluate(sets, thr):
    tp = fp = fn = 0
    exact = 0
    for faces, truth in sets:
        people = cluster_faces(faces, thr)
        pred = {}
        for cid, person in enumerate(people):
            for f in person.faces:
                pred[id(f)] = cid
        p = [pred[id(f)] for f in faces]
        for a, b in itertools.combinations(range(len(faces)), 2):
            st, sp = truth[a] == truth[b], p[a] == p[b]
            if st and sp:
                tp += 1
            elif sp:
                fp += 1
            elif st:
                fn += 1
        # partição exata: mesma estrutura de grupos que a verdade
        if all((truth[a] == truth[b]) == (p[a] == p[b])
               for a, b in itertools.combinations(range(len(faces)), 2)):
            exact += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, f1, exact / len(sets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--sets", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = np.load(args.groups)
    rng = np.random.default_rng(args.seed)

    grid = [round(x, 3) for x in np.arange(0.12, 0.31, 0.01)]
    train_sets = make_sets(d, 0, args.sets, rng, args.tta)
    print(f"train: {len(train_sets)} conjuntos de {N_PERSONS} pessoas x {N_PHOTOS} fotos")
    rows = []
    for thr in grid:
        prec, rec, f1, ex = evaluate(train_sets, thr)
        rows.append((thr, f1))
        print(f"  train thr={thr:.2f}: precisão={prec:.4f} revocação={rec:.4f} F1={f1:.4f} partição exata={ex:.3f}")
    max_f1 = max(f for _, f in rows)
    plateau = [t for t, f in rows if f >= max_f1 - 1e-9]
    thr = round(float(np.mean(plateau)), 3)  # centro do platô de F1 máximo, não a primeira ponta
    print(f"limiar de agrupamento escolhido no train: {thr:.3f} (F1 máx={max_f1:.4f}, platô {min(plateau):.2f}-{max(plateau):.2f})")

    if args.final:
        test_sets = make_sets(d, 1, args.sets, rng, args.tta)
        prec, rec, f1, ex = evaluate(test_sets, thr)
        print(f"TEST ({len(test_sets)} conjuntos, limiar={thr:.2f}): precisão={prec:.4f} revocação={rec:.4f} F1={f1:.4f} partição exata={ex:.3f}")


if __name__ == "__main__":
    main()

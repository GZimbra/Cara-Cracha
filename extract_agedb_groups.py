"""
Extrai embeddings de 2 imagens por identidade do AgeDB, com identidade e split salvos.
Usado para medir o agrupamento completo (várias pessoas, várias fotos).

Split por identidade: ids pares -> train (0), ímpares -> test (1).

Uso:
  python extract_agedb_groups.py /caminho/agedb_train.parquet /caminho/saida.npz [--per-id 2] [--seed 0]

Saída: npz com
  emb (N x 512), emb_flip (N x 512), ident (N), split (N), age (N), miss (N, bool)
"""

import argparse
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from insightface.app import FaceAnalysis

from extract_agedb import decode, best_face_emb  # noqa: E402  (mesmo diretório)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--per-id", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    t = pq.read_table(args.parquet, columns=["image", "identity", "age"]).to_pydict()
    by_id = defaultdict(list)
    for i, ident in enumerate(t["identity"]):
        by_id[ident].append(i)
    ids = sorted(by_id)

    chosen = []
    for k, ident in enumerate(ids):
        idxs = by_id[ident]
        if len(idxs) < args.per_id:
            continue
        pick = rng.choice(idxs, args.per_id, replace=False)
        for i in pick:
            chosen.append((int(i), ident, 0 if k % 2 == 0 else 1))
    print(f"identidades={len(set(c[1] for c in chosen))} imagens={len(chosen)}", flush=True)

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))

    N = len(chosen)
    emb = np.zeros((N, 512), np.float32)
    emb_f = np.zeros((N, 512), np.float32)
    miss = np.zeros(N, bool)
    ident_arr = np.array([c[1] for c in chosen])
    split = np.array([c[2] for c in chosen])
    age = np.array([t["age"][c[0]] for c in chosen])
    for k, (i, _, _) in enumerate(chosen):
        e, ef = best_face_emb(app, decode(t["image"][i]))
        if e is None:
            miss[k] = True
        else:
            emb[k], emb_f[k] = e, ef
        if k % 200 == 0:
            print(f"imagens {k}/{N}", flush=True)
    np.savez(args.out, emb=emb, emb_flip=emb_f, ident=ident_arr, split=split, age=age, miss=miss)
    print(f"salvo {args.out}: {N} imagens, sem rosto={int(miss.sum())}", flush=True)


if __name__ == "__main__":
    main()

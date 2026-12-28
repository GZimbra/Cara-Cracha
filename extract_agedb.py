"""
Monta pares do AgeDB (diferença de idade) e extrai embeddings, com e sem flip horizontal (TTA).

Divisão por identidade: identidades pares -> train, ímpares -> test (sem vazamento de pessoa).
Pares positivos: mesma identidade com diferença de idade >= MIN_GAP anos.
Pares negativos: identidades diferentes, sorteados ao acaso.

Uso:
  python extract_agedb.py /caminho/agedb_train.parquet /caminho/saida.npz [--n-pos 800] [--n-neg 800] [--min-gap 10]

Saída: npz com
  emb0, emb1, emb0f, emb1f  (P x 512)  embeddings normalizados; sufixo f = imagem espelhada
  label (P), split (P: 0=train 1=test), gap (P), miss (P, bool: sem rosto válido)
"""

import argparse
import io
from collections import defaultdict

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from insightface.app import FaceAnalysis


def decode(img_field) -> np.ndarray:
    pil = Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def best_face_emb(app: FaceAnalysis, im: np.ndarray):
    """Rosto com det >= 0.5 mais próximo do centro; devolve (emb, emb_flip) ou (None, None)."""
    def pick(img):
        faces = [f for f in app.get(img) if f.det_score >= 0.5]
        if not faces:
            return None
        h, w = img.shape[:2]
        def dist(f):
            x1, y1, x2, y2 = f.bbox
            return np.hypot((x1 + x2) / 2 - w / 2, (y1 + y2) / 2 - h / 2)
        return min(faces, key=dist).normed_embedding.astype(np.float32)
    e = pick(im)
    if e is None:
        return None, None
    ef = pick(cv2.flip(im, 1))
    return e, ef if ef is not None else e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--n-pos", type=int, default=800)
    ap.add_argument("--n-neg", type=int, default=800)
    ap.add_argument("--min-gap", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    t = pq.read_table(args.parquet, columns=["image", "identity", "age"]).to_pydict()
    n = len(t["identity"])
    by_id = defaultdict(list)
    for i, ident in enumerate(t["identity"]):
        by_id[ident].append(i)

    ids = sorted(by_id)
    split_of = {ident: (0 if k % 2 == 0 else 1) for k, ident in enumerate(ids)}

    pairs = []  # (i, j, label, split, gap)
    for split in (0, 1):
        pos_target = args.n_pos
        cand = []
        for ident in ids:
            if split_of[ident] != split:
                continue
            idxs = by_id[ident]
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    gap = abs(t["age"][idxs[a]] - t["age"][idxs[b]])
                    if gap >= args.min_gap:
                        cand.append((idxs[a], idxs[b], gap))
        rng.shuffle(cand)
        for i, j, g in cand[:pos_target]:
            pairs.append((i, j, 1, split, g))

        split_ids = [x for x in ids if split_of[x] == split]
        neg = 0
        while neg < args.n_neg:
            a, b = rng.choice(len(split_ids), 2, replace=False)
            ia, ib = by_id[split_ids[a]], by_id[split_ids[b]]
            i, j = int(rng.choice(ia)), int(rng.choice(ib))
            pairs.append((i, j, 0, split, abs(t["age"][i] - t["age"][j])))
            neg += 1

    need = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    print(f"pares={len(pairs)} imagens_necessarias={len(need)}", flush=True)

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    cache = {}
    for k, idx in enumerate(need):
        cache[idx] = best_face_emb(app, decode(t["image"][idx]))
        if k % 200 == 0:
            print(f"imagens {k}/{len(need)}", flush=True)

    P = len(pairs)
    out = {k: np.zeros((P, 512), np.float32) for k in ("emb0", "emb1", "emb0f", "emb1f")}
    label = np.zeros(P, int)
    split = np.zeros(P, int)
    gap = np.zeros(P, int)
    miss = np.zeros(P, bool)
    for p, (i, j, lab, sp, g) in enumerate(pairs):
        (e0, e0f), (e1, e1f) = cache[i], cache[j]
        label[p], split[p], gap[p] = lab, sp, g
        if e0 is None or e1 is None:
            miss[p] = True
            continue
        out["emb0"][p], out["emb0f"][p] = e0, e0f
        out["emb1"][p], out["emb1f"][p] = e1, e1f
    np.savez(args.out, label=label, split=split, gap=gap, miss=miss, **out)
    print(f"salvo {args.out}: {P} pares, sem rosto={int(miss.sum())}", flush=True)


if __name__ == "__main__":
    main()

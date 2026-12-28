"""
Extrai embeddings de TODOS os rostos de cada imagem dos pares do LFW e salva em .npz.
A escolha do rosto-alvo (maior área, entre rostos com det_score >= 0.5) é feita em eval_threshold.py.

Uso:
  python calibrate_lfw.py /caminho/train.parquet /caminho/test.parquet /caminho/saida_dir

Saída por split: <saida_dir>/<split>_faces.npz com
  emb   (F x 512)  embedding L2-normalizado de cada rosto
  area  (F)        área do bbox em px
  det   (F)        det_score
  owner (F)        índice da imagem: 2*pair (img_0) ou 2*pair+1 (img_1)
  cx, cy (F)       centro do bbox em px; W (F) largura da imagem
  label (P)        rótulo do par (1 = mesma pessoa, 0 = diferente)
  n_img (int)      número de imagens = 2*P
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from insightface.app import FaceAnalysis


def load_app(det_size: int = 320, model: str = "buffalo_l") -> FaceAnalysis:
    app = FaceAnalysis(name=model, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def run(parquet_path: str, out_path: str, app: FaceAnalysis) -> None:
    t = pq.read_table(parquet_path).to_pydict()
    n_pairs = len(t["pair"])
    emb, area, det, owner, cx, cy, W = [], [], [], [], [], [], []
    for i in range(n_pairs):
        for k, key in enumerate(("img_0", "img_1")):
            img_idx = 2 * i + k
            im = cv2.imdecode(np.frombuffer(t[key][i]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            for f in app.get(im):
                x1, y1, x2, y2 = f.bbox
                emb.append(f.normed_embedding.astype(np.float32))
                area.append(float((x2 - x1) * (y2 - y1)))
                cx.append(float((x1 + x2) / 2))
                cy.append(float((y1 + y2) / 2))
                W.append(float(im.shape[1]))
                det.append(float(f.det_score))
                owner.append(img_idx)
        if i % 100 == 0:
            print(f"{Path(parquet_path).name}: {i}/{n_pairs}", flush=True)
    np.savez(out_path,
             emb=np.stack(emb) if emb else np.zeros((0, 512), np.float32),
             area=np.array(area), det=np.array(det), owner=np.array(owner),
             cx=np.array(cx), cy=np.array(cy), W=np.array(W),
             label=np.array(t["pair"]), n_img=2 * n_pairs)
    print(f"salvo {out_path}: {n_pairs} pares, {len(emb)} rostos", flush=True)


if __name__ == "__main__":
    # uso: calibrate_lfw.py train.parquet test.parquet saida_dir [modelo] [--train-only]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    train_p, test_p, out_dir = args[0], args[1], Path(args[2])
    model = args[3] if len(args) > 3 else "buffalo_l"
    out_dir.mkdir(parents=True, exist_ok=True)
    app = load_app(model=model)
    run(train_p, str(out_dir / "train_faces.npz"), app)
    if "--train-only" not in sys.argv:
        run(test_p, str(out_dir / "test_faces.npz"), app)

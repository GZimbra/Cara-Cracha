"""
Verifica quais rostos pertencem à mesma pessoa em um conjunto de fotos.

Pipeline:
  1. Detecção de todos os rostos em cada foto (RetinaFace, via InsightFace buffalo_l).
  2. Embedding facial de 512 dimensões por rosto (ArcFace, pré-treinado).
  3. Agrupamento aglomerativo (average linkage em similaridade cosseno) com restrição:
     dois rostos da mesma foto nunca entram no mesmo grupo (cannot-link).
  4. Cada grupo = uma pessoa distinta. Mostra em quais fotos ela aparece.

Uso:
  python face_match.py foto1.jpg foto2.jpg ... [--threshold 0.35] [--min-det 0.6] [--min-face 40] [--json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Limiar de similaridade cosseno (ArcFace buffalo_l). Acima disso: mesma pessoa.
# Calibrar com um conjunto rotulado do seu domínio antes de produção.
DEFAULT_THRESHOLD = 0.20  # limiar do agrupamento: escolhido no train do AgeDB (eval_groups.py), medido no test: ver README


@dataclass
class Face:
    image: str
    index: int
    bbox: list[float]
    det_score: float
    embedding: np.ndarray


@dataclass
class Person:
    id: int
    faces: list[Face] = field(default_factory=list)

    @property
    def images(self) -> list[str]:
        return sorted({f.image for f in self.faces})

    def images_set(self) -> set[str]:
        return {f.image for f in self.faces}


class FaceMatcher:
    def __init__(self, model_name: str = "buffalo_l", det_size: int = 640, ctx_id: int = -1):
        # ctx_id=-1 -> CPU. Para GPU: ctx_id=0 e providers=['CUDAExecutionProvider'].
        self.app = FaceAnalysis(
            name=model_name,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
        )
        self.app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))

    def detect(self, image_path: str, min_det: float, min_face: int) -> list[Face]:
        img = cv2.imread(image_path)  # BGR uint8
        if img is None:
            raise ValueError(f"Não foi possível ler a imagem: {image_path}")
        faces: list[Face] = []
        for raw in self.app.get(img):
            x1, y1, x2, y2 = raw.bbox
            if raw.det_score < min_det:
                continue
            if min(x2 - x1, y2 - y1) < min_face:
                continue
            emb = raw.normed_embedding  # já L2-normalizado
            faces.append(
                Face(
                    image=Path(image_path).name,
                    index=len(faces),
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    det_score=float(raw.det_score),
                    embedding=emb.astype(np.float32),
                )
            )
        return faces


def cluster_faces(faces: list[Face], threshold: float) -> list[Person]:
    """
    Average-linkage aglomerativo com cannot-link por foto.
    Complexidade O(n^3) no pior caso: adequado para dezenas de rostos (5-6 fotos).
    """
    if not faces:
        return []

    emb = np.stack([f.embedding for f in faces])
    sim = emb @ emb.T  # similaridade cosseno (embeddings normalizados)

    clusters: list[list[int]] = [[i] for i in range(len(faces))]

    def images_of(cluster: list[int]) -> set[str]:
        return {faces[i].image for i in cluster}

    def avg_sim(a: list[int], b: list[int]) -> float:
        return float(sim[np.ix_(a, b)].mean())

    while True:
        best, best_pair = -1.0, None
        for i, j in itertools.combinations(range(len(clusters)), 2):
            # cannot-link: não juntar dois grupos que já têm rosto na mesma foto
            if images_of(clusters[i]) & images_of(clusters[j]):
                continue
            s = avg_sim(clusters[i], clusters[j])
            if s > best:
                best, best_pair = s, (i, j)
        if best_pair is None or best < threshold:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]

    people = []
    for pid, idxs in enumerate(sorted(clusters, key=lambda c: min(c)), start=1):
        people.append(Person(id=pid, faces=[faces[k] for k in sorted(idxs)]))
    return people


def analyze(image_paths: list[str], threshold: float, min_det: float, min_face: int,
            matcher: FaceMatcher | None = None) -> dict:
    matcher = matcher or FaceMatcher()
    all_faces: list[Face] = []
    per_image: dict[str, int] = {}
    for p in image_paths:
        fs = matcher.detect(p, min_det, min_face)
        per_image[Path(p).name] = len(fs)
        all_faces.extend(fs)

    people = cluster_faces(all_faces, threshold)
    # Mesma pessoa em todas as fotos com rosto?
    images_with_faces = {n for n, c in per_image.items() if c > 0}
    everyone_in_all = any(p.images_set() >= images_with_faces for p in people) if images_with_faces else False

    return {
        "threshold": threshold,
        "faces_per_image": per_image,
        "people": [
            {
                "person_id": p.id,
                "images": p.images,
                "faces": [{"image": f.image, "index": f.index, "bbox": f.bbox,
                           "det_score": round(f.det_score, 3)} for f in p.faces],
            }
            for p in people
        ],
        "single_person_in_all_photos": everyone_in_all,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="caminhos das fotos")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--min-det", type=float, default=0.6, help="score mínimo do detector")
    ap.add_argument("--min-face", type=int, default=40, help="menor lado do rosto em px")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    result = analyze(args.images, args.threshold, args.min_det, args.min_face)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(f"Limiar: {result['threshold']}")
    for name, n in result["faces_per_image"].items():
        print(f"  {name}: {n} rosto(s)")
    print(f"Pessoas distintas: {len(result['people'])}")
    for p in result["people"]:
        print(f"  Pessoa {p['person_id']}: aparece em {', '.join(p['images'])}")
    print("Alguma pessoa presente em todas as fotos com rosto:", "sim" if result["single_person_in_all_photos"] else "não")
    return 0


if __name__ == "__main__":
    sys.exit(main())

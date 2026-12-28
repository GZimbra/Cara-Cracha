<div align="center">
  <img src="docs/img/banner.svg" width="100%" alt="Cara-Cracha: verificador de pessoas entre fotos" />

  <h1>《 Cara-Cracha — Mesma pessoa entre fotos 》</h1>

  <p>Recebe de 5 a 6 fotos, detecta todos os rostos e agrupa por identidade. Diz quantas pessoas distintas aparecem e em quais fotos cada uma está. Roda em CPU, sem backend e sem treino.</p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.13" />
    <img src="https://img.shields.io/badge/InsightFace-buffalo__l-555555?style=flat-square" alt="InsightFace buffalo_l" />
    <img src="https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?style=flat-square" alt="ONNX Runtime CPU" />
    <img src="https://img.shields.io/badge/OpenCV-headless-5C3EE8?style=flat-square" alt="OpenCV headless" />
  </p>
</div>

> [!WARNING]
> O limiar padrão (0.20) foi medido em bases públicas (LFW e AgeDB), não em fotos reais do seu caso. Antes de confiar no resultado, calibre com pares rotulados do seu conjunto.

## Sumário
- [Sobre o Repositório](#sobre-o-repositório)
- [Projeto](#projeto)
  - [Recursos](#recursos)
  - [Fluxo](#fluxo)
  - [Segurança](#segurança)
  - [Limitações conhecidas](#limitações-conhecidas)
- [Módulos](#módulos)
- [Tecnologias](#tecnologias)
- [Como Rodar](#como-rodar)
- [Medições](#medições)
- [Decisões e Desafios](#decisões-e-desafios)

## Sobre o Repositório
Resolve um problema específico: dado um conjunto pequeno de fotos (5 a 6), dizer quem é quem. Como 5 ou 6 fotos não treinam uma rede, o código usa modelos pré-treinados e só orquestra detecção, embedding e agrupamento.

A decisão de identidade não usa LLM. O código foi escrito com ajuda do Claude (Haiku), mas o modelo de reconhecimento facial não participa do resultado.

```text
face_match.py             pipeline principal: detecção, embedding, agrupamento e CLI
extract_agedb.py          monta pares do AgeDB e extrai embeddings (com e sem flip)
extract_agedb_groups.py   extrai 2 imagens por identidade do AgeDB, para simular fotos de grupo
calibrate_lfw.py          extrai embeddings de todos os rostos dos pares do LFW
eval_threshold.py         escolhe o limiar no train do LFW e mede no test
eval_agedb.py             compara sem TTA e com flip TTA nos pares do AgeDB
eval_groups.py            mede o agrupamento completo (cluster_faces) em conjuntos de 6 pessoas
```

## Projeto

### Recursos
- **Detecção:** RetinaFace via InsightFace `buffalo_l`. Descarta rosto com score abaixo de `--min-det` (padrão 0.6) e rosto cujo menor lado fica abaixo de `--min-face` px (padrão 40).
- **Embedding:** ArcFace, 512 dimensões, já L2-normalizado. A similaridade é o produto escalar entre embeddings.
- **Agrupamento:** average linkage em similaridade cosseno. Para de fundir quando a melhor junção fica abaixo de `--threshold` (padrão 0.20).
- **Cannot-link:** dois grupos com rosto na mesma foto nunca são fundidos.
- **Saída:** texto, ou JSON com `threshold`, `faces_per_image`, `people` (com `bbox` e `det_score` de cada rosto) e `single_person_in_all_photos`.

### Fluxo
```mermaid
flowchart LR
    A[Fotos] --> B[Detecção<br/>RetinaFace]
    B -->|score e tamanho mínimos| C[Embedding<br/>ArcFace 512-d]
    C --> D[Matriz de similaridade]
    D --> E[Agrupamento<br/>average linkage]
    E -->|cannot-link por foto| E
    E -->|melhor junção abaixo do limiar| F[(Pessoas distintas)]
```

### Segurança
- Dado biométrico é dado pessoal sensível (LGPD, art. 5º, II). Defina base legal e finalidade antes de processar fotos de terceiros.
- O código não faz chamadas de rede. A única saída é o download do modelo `buffalo_l` (~280 MB) na primeira execução, para `~/.insightface/models/`.
- Bases de teste, pesos e fotos ficam fora do repositório (ver `.gitignore`).

### Limitações conhecidas
- **Limiar não calibrado para o seu caso.** 0.20 vem de LFW (pares 1 a 1) e de conjuntos simulados do AgeDB.
- **Rostos pequenos, de perfil, de costas ou com máscara** não passam do filtro e somem do agrupamento. Veja `faces_per_image` na saída.
- **Nome de arquivo como chave de foto:** `detect` usa `Path(image_path).name`. Duas fotos com o mesmo nome em pastas diferentes viram uma só, e o cannot-link deixa de funcionar entre elas.
- **Só CPU:** `FaceMatcher` fixa `CPUExecutionProvider`. O comentário cita GPU, mas o parâmetro não está exposto na CLI.
- **Complexidade:** `cluster_faces` é O(n³) no pior caso. Serve para dezenas de rostos, não para milhares.
- **Carga do modelo:** `analyze` cria um `FaceMatcher` novo a cada chamada se nenhum for passado, e recarrega o modelo.

## Módulos
| Módulo | Entrega | Descrição |
| --- | --- | --- |
| `face_match.py` | CLI e funções `FaceMatcher`, `cluster_faces`, `analyze` | Detecta, gera embedding e agrupa as fotos informadas |
| `extract_agedb.py` | `.npz` com pares | Pares positivos com diferença de idade ≥ `--min-gap` (padrão 10) e negativos sorteados; split por identidade |
| `extract_agedb_groups.py` | `.npz` por identidade | `--per-id` imagens por identidade (padrão 2) |
| `calibrate_lfw.py` | `.npz` por split | Embeddings de todos os rostos das imagens dos pares do LFW |
| `eval_threshold.py` | limiar de pares | Escolhe o limiar no `--split train`; `--final` mede o `test` uma vez |
| `eval_agedb.py` | comparação sem TTA e com flip | `--final` mede o `test` com o limiar do train |
| `eval_groups.py` | limiar de agrupamento | Varre limiares no train; `--final` mede no test; `--tta` usa média de emb e flip |

## Tecnologias
| Tecnologia | Uso |
| --- | --- |
| Python 3.13 | Versão em que o código foi executado (inferida de `__pycache__/*.cpython-313.pyc`) |
| InsightFace (`buffalo_l`) | RetinaFace para detecção e ArcFace `w600k_r50` para embedding |
| ONNX Runtime | Execução dos modelos |
| OpenCV (headless) | Leitura das imagens |
| NumPy | Similaridade e agrupamento |
| PyArrow, Pillow | Leitura dos parquet e decodificação de imagens nos scripts de extração |

## Como Rodar

### Pré-requisitos
- Python 3.13 (versão usada localmente).
- Cerca de 280 MB para o modelo `buffalo_l`.
- Para reproduzir as medições: as bases LFW (`logasja/lfw`) e AgeDB (`ljnlonoljpiljm/agedb`) em parquet, no Hugging Face.

### Passos
```bash
python3 -m venv venv
./venv/bin/pip install numpy opencv-python-headless onnxruntime insightface
```

Os scripts de extração e avaliação também precisam de:
```bash
./venv/bin/pip install pyarrow pillow
```

Não há `requirements.txt`. Os pacotes acima são os que aparecem nos imports.

Uso:
```bash
./venv/bin/python face_match.py foto1.jpg foto2.jpg foto3.jpg foto4.jpg foto5.jpg
./venv/bin/python face_match.py *.jpg --threshold 0.20 --json
```

### Configuração
| Opção | Uso | Padrão |
| --- | --- | --- |
| `--threshold` | Similaridade mínima para considerar a mesma pessoa | 0.20 |
| `--min-det` | Score mínimo do detector | 0.6 |
| `--min-face` | Menor lado do rosto em px | 40 |
| `--json` | Saída em JSON | desligado |

### Reprodução das medições
```bash
./venv/bin/python calibrate_lfw.py train.parquet test.parquet emb_dir buffalo_l   # ~25 min em CPU
./venv/bin/python eval_threshold.py emb_dir --split train --final
./venv/bin/python extract_agedb_groups.py agedb_train.parquet groups.npz --per-id 2
./venv/bin/python eval_groups.py groups.npz --sets 200 --final
```

## Medições
Os números abaixo vêm de execuções anteriores, feitas com as bases completas. Esta reescrita do README não os reproduziu.

### LFW (pares 1 a 1)
Limiar escolhido só no `train` (1000 pares). Medido uma vez no `test` (2200 pares), que não entrou na escolha.

| Medida | Valor |
| --- | --- |
| Limiar (escolhido no train) | 0.213 |
| Acerto no train (calibração) | 99.6% |
| **Acerto no test (held-out)** | **99.86%** |
| Mesma pessoa reconhecida (TPR) no test | 99.73% |
| Pessoas diferentes separadas (TNR) no test | 100% |
| Pares sem rosto válido | 0 |

Regra de seleção do rosto-alvo: rosto com det ≥ 0.5 mais próximo do centro. Maior área ou maior det_score pegavam pessoas de fundo e derrubavam o acerto para ~95%.

O LFW tem uma pessoa-alvo centralizada por foto. O `face_match.py` não depende dessa regra: agrupa todos os rostos. O limiar, porém, veio de pares 1 para 1 e precisa ser recalibrado com fotos do seu caso.

Modelo: `buffalo_l` (RetinaFace + ArcFace w600k_r50). `antelopev2` (glintr100) foi testado no train com o mesmo resultado, então o modelo não era o gargalo.

### AgeDB (diferença de idade)
Split por identidade (ids pares no train, ímpares no test). Pares positivos com diferença de idade ≥ 10 anos.

| Medida (test, medido uma vez) | Sem TTA (limiar 0.165) | Flip TTA (limiar 0.197) |
| --- | --- | --- |
| Acerto | 97.3% | 97.4% |
| Mesma pessoa reconhecida (TPR) | 95.6% | 95.3% |
| Pessoas diferentes separadas (TNR) | 99.0% | 99.5% |
| Só pares com gap ≥ 20 anos ou negativos | 97.3% | 97.3% |

### Agrupamento com 3 pessoas por conjunto
300 conjuntos sorteados no train (escolha do limiar), 3 pessoas × 2 fotos cada.

| Limiar | Precisão (sem TTA) | Revocação (sem TTA) |
| --- | --- | --- |
| 0.165 | 95.2% | 97.1% |
| 0.197 | 96.9% | 96.4% |
| 0.210 | 96.9% | 96.4% |

Flip TTA ganha ~0.1 ponto, dentro do ruído, e dobra o processamento. Limiares entre 0.197 e 0.21 dão o melhor equilíbrio entre juntar pessoas diferentes e separar a mesma pessoa.

### Agrupamento com 6 pessoas em 6 fotos
Conjuntos simulados: 6 pessoas por conjunto, 2 imagens por pessoa, cada imagem numa foto diferente. Uma foto pode ter rostos de pessoas distintas, mas nunca duas imagens da mesma pessoa. Split por identidade: 283 no train, 283 no test. Limiar no centro do platô de F1 máximo do train. Medido no test uma vez, 200 conjuntos.

| Medida (test) | Sem TTA (limiar 0.20) | Flip TTA (limiar 0.18) |
| --- | --- | --- |
| Precisão | 99.8% | 99.0% |
| Revocação | 97.5% | 97.8% |
| F1 | 98.65% | 98.41% |
| Partição exata (todas as relações corretas) | 85.5% | 86.5% |

O platô de F1 máximo no train vai de 0.17 a 0.23, então o agrupamento tolera a escolha dentro dessa faixa. Limiar de agrupamento e limiar par a par ficaram próximos (0.20 e 0.21), por isso o código usa um valor só.

Limitações: 200 conjuntos e 1 semente. A incerteza da revocação é de cerca de ±1 ponto. Fotos de grupo reais (rostos pequenos, de costas, com máscara) não estão nesta simulação.

## Decisões e Desafios

<details>
<summary><b>Modelo pré-treinado em vez de treino próprio</b></summary>

Com 5 a 6 fotos não há o que treinar. A escolha foi InsightFace `buffalo_l`, sem ajuste. O custo é depender de um limiar calibrado no seu domínio, que o código não faz sozinho.

</details>

<details>
<summary><b>Average linkage com cannot-link por foto</b></summary>

Average linkage usa a média de similaridade entre todos os pares de dois grupos, não só o par mais parecido. Cannot-link impede fundir dois grupos que já têm rosto na mesma foto, porque isso seria a mesma pessoa duas vezes na mesma imagem. O custo é O(n³) no pior caso, aceitável para dezenas de rostos.

</details>

<details>
<summary><b>Um limiar só para pares e para agrupamento</b></summary>

Os limiares medidos ficaram em 0.20 (agrupamento) e 0.21 (pares). O código usa 0.20 nos dois casos. O platô de F1 no train vai de 0.17 a 0.23, então a diferença não muda o resultado de forma relevante.

</details>

---

<div align="center">
  <sub>Desenvolvido por <a href="https://github.com/GZimbra">GZimbra</a></sub>
</div>

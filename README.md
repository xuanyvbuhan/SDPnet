# SDPnet

**Sensor-Dependent Perturbation Network for Optical–SAR Land-Cover Segmentation**

SDPnet learns to segment land cover when parts of an optical image are missing.
During training, the network sees co-registered optical and synthetic aperture
radar (SAR) tiles with different radiometry, gap sizes and fill values. Each
labeled pixel still contributes to the segmentation loss, even inside a gap.
At inference, a single five-channel SegFormer-B2 pass produces the class
probabilities. Class frequencies estimated on source validation tiles adjust
the final decision.

This repository implements the **MSLCC cross-city experiments** in both
directions between Berlin and Munich. The supplementary EarthMiss experiments
and comparison methods are outside the scope of this release. The original
imagery, labels and trained checkpoints are not distributed here.

## Quick start

Use Python 3.12. For GPU training, install the [PyTorch 2.7.1 build](https://pytorch.org/get-started/previous-versions/#v271)
appropriate for your CUDA environment first. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run on CPU with synthetic images and randomly initialized weights.
They require no downloads after installation. The reference training setup
used PyTorch 2.7.1 with CUDA 12.8, BF16 autocast and Transformers 4.51.3.
Use `--device cpu` for FP32 execution without a GPU. Training from scratch
is substantially slower on CPU.

## Inputs

1. Obtain [MSLCC from DLR](https://www.dlr.de/en/eoc/about-us/remote-sensing-technology-institute/photogrammetry-and-image-analysis/public-datasets/mslcc)
   under its data terms. Pass the directory containing `images/` and `annotations/`
   to `--data`. The loader handles both channel-first and channel-last TIFFs.
2. Download the [MiT-B2 ImageNet encoder](https://huggingface.co/nvidia/mit-b2/resolve/3bb39e8739149c3777d0325349b2a6c32c6413db/pytorch_model.bin)
   from [NVIDIA](https://huggingface.co/nvidia/mit-b2) for initialization.
   The reference file has SHA-256
   `4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f`.

```text
data/MSLCC/
├── annotations/
│   ├── berlin_anno.tif
│   └── munich_anno.tif
└── images/
    ├── Berlin_s1.tif
    ├── Berlin_s2.tif
    ├── Munich_s1.tif
    └── Munich_s2.tif
weights/
└── pytorch_model.bin
```

The optical bands are blue, green, red and near-infrared, in that order.
The fifth channel is SAR. The RGB filters are reordered to match the first
three channels. The near-infrared and SAR filters start at zero.

## Train and evaluate

For Berlin → Munich, train on Berlin, select the checkpoint and score
exponent on Berlin validation tiles, then evaluate on Munich.

```bash
python train.py --data data/MSLCC --encoder weights/pytorch_model.bin --direction b2m --seed 123 --out runs/b2m_123
python evaluate.py --data data/MSLCC --run runs/b2m_123
```

For Munich → Berlin, use a new run directory.

```bash
python train.py --data data/MSLCC --encoder weights/pytorch_model.bin --direction m2b --seed 123 --out runs/m2b_123
python evaluate.py --data data/MSLCC --run runs/m2b_123
```

Use seeds `123`, `456` and `789` in each direction for the three-run protocol.
Change the output directory for each run. Training regenerates the split,
normalization statistics and sparse labels from the TIFFs. It reads the
target SAR header for grid dimensions and uses only source data for fitting.
The target city was inspected during research development, so the reported
cross-city comparisons are retrospective. GPU training can vary slightly
between runs, even with the same seed.

| Run artifact | Contents |
| --- | --- |
| `protocol.json` | Tile coordinates, source statistics and sparse pixel indices |
| `warmup.pt`, `sdpnet.pt` | Selected initialization and final segmentation weights |
| `warmup.csv`, `sdpnet.csv` | Per-update training logs |
| `selection.json` | Source validation scores, selected exponent, class counts, normalization and file hashes |
| `target.json` | Clean and masked OA, AA, mIoU and pooled confusion matrices |

## Predict one tile

Inference needs only `sdpnet.pt` and its matching `selection.json`. Prepare a
NumPy archive with **raw**, aligned arrays. The optional binary mask marks
missing optical pixels with 1. The predictor standardizes both inputs using
the training statistics and fills masked optical pixels with standardized zero.

For example, the following snippet extracts the first Munich tile and
simulates a central optical gap. The benchmark instead places its gaps
deterministically from each tile's coordinates.

```python
import numpy as np
import tifffile

optical = tifffile.imread("data/MSLCC/images/Munich_s2.tif")
if optical.shape[-1] == 4:
    optical = np.moveaxis(optical, -1, 0)
sar = tifffile.imread("data/MSLCC/images/Munich_s1.tif").squeeze()
missing = np.zeros((96, 96), dtype=bool)
missing[14:82, 14:82] = True
np.savez("tile.npz", optical=optical[:, :96, :96], sar=sar[None, :96, :96], missing=missing)
```

```bash
python predict.py --run runs/b2m_123 --input tile.npz --out prediction.npy
```

The output is a 96 × 96 array of unsigned 8-bit class IDs. IDs 0–3 denote
agriculture, forest, built-up area and water. In the original annotation
TIFFs, 1–4 encode these classes and 0 is ignored.

## Method and evaluation protocol

| Component | Implementation |
| --- | --- |
| Source tiles and sparse supervision | [data.py](sdpnet/data.py) |
| Sensor-dependent perturbations and area gradients | [perturbations.py](sdpnet/perturbations.py) |
| Early fusion and multiscale segmentation | [model.py](sdpnet/model.py) |
| Initialization, optimization and weight averaging | [training.py](sdpnet/training.py) |
| Source validation, class scores, gap masks and metrics | [evaluation.py](sdpnet/evaluation.py) |

- **Sampling.** Nonoverlapping 96 × 96 tiles are grouped into 384-pixel
  blocks for a fixed 4:1 source split. Approximately equal class quotas
  allocate 1% of valid source training labels. Validation uses dense labels.
- **Training.** Four epochs with random rectangular masks initialize the
  network. Five more epochs use sensor-specific radiometric perturbations,
  hard masks with smooth surrogate gradients, and variable optical fill.
  The two area logits receive a reversed segmentation gradient and an
  ordinary area penalty. Neither is needed at inference.
- **Selection.** The initialization maximizes masked validation mIoU. The
  continuation ranks exponentially averaged weights by masked mean
  (OA + AA) / 2, with mIoU breaking ties. West and east validation folds
  exclude the central block column. Each fold uses the opposite fold's
  counts to evaluate exponents 0, 0.15, 0.30, 0.45 and 0.60. Mean masked
  mIoU selects the exponent, followed by masked (OA + AA) / 2 and clean mIoU.
  Deployment pools counts from both folds.
- **Evaluation.** Each tile is scored clean and with a deterministic
  68 × 68 optical gap (approximately 50% of the tile). SAR is retained.
  Class probabilities are multiplied by `max(source_frequency, 0.015) ** gamma`
  before taking the argmax. Rows of each pooled confusion matrix are true
  labels and columns are predictions. Overall accuracy (OA), average class
  recall (AA) and mean intersection over union (mIoU) are reported in percent.

## References

- R. Bahmanyar, D. Espinoza-Molina and M. Datcu.
  [Multisensor Earth Observation Image Classification Based on a Multimodal Latent Dirichlet Allocation Model](https://doi.org/10.1109/LGRS.2018.2794511).
  IEEE Geoscience and Remote Sensing Letters, 2018.
- E. Xie et al. [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203).
  NeurIPS, 2021.

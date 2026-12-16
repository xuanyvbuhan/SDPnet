# SDPnet

**Sensor-Dependent Perturbation Network for optical–SAR land-cover segmentation**

SDPnet studies semantic segmentation when optical imagery has local gaps and only a sparse set of source-region labels is used for training. The model uses four optical channels and one SAR channel with a SegFormer-B2 backbone. Sensor-specific radiometric perturbations, local masks with variable optical fill, trainable mask-area logits, sparse-label supervision, and source-derived class-score adjustment are implemented in the research scripts.

## Repository status

This repository is a code snapshot prepared from the project’s research workspace. It does not include satellite imagery, annotations, data protocol files, trained checkpoints, or pretrained model weights. The full experiment orchestration expects the project’s sealed source splits and initialization artifacts. Those inputs must be obtained and configured separately before the training and evaluation entrypoints can run. This repository does not yet provide a one-command reproduction from a fresh clone.

The MSLCC target regions were inspected during model development. Results reported for these regions are retrospective comparisons. The code and this description do not establish an independent target-set evaluation.

## Model and experiment code

- `src/run_mslcc_segformer_b2.py` defines the five-channel SegFormer-B2 model used as the segmentation backbone and the channel initialization procedure.
- `src/tune_mslcc_cross_city.py` contains the sensor-specific training perturbations, learnable rectangle-area mechanism, sparse-label training, source validation, and scoring functions.
- `src/refine_mslcc_miou_20261210.py` records the source-selected scoring refinement used in the reported study.
- `src/review_controls_20261211.py` evaluates the frozen single-network scoring controls.
- `model_release_20261203/model.py` is a historical project model dependency used by legacy initialization and comparison utilities. It is not an additional expert in SDPnet deployment inference.
- The remaining Python files in `src/` are local dependencies imported by the entrypoints above, including data loading, spatial-fold handling, metrics, controls, and audit utilities.

SDPnet deployment uses one SegFormer prediction pass followed by the source-selected class-score adjustment. The optional frozen reference in the experiments is an internal comparison control.

## Runtime

The project was developed with Python 3.12, PyTorch 2.7.1, and Transformers 4.51.3. CUDA is recommended for the training scripts. Install PyTorch for the CUDA version available on your system, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

The SegFormer-B2 configuration directory is supplied through the environment variable `SDPNET_SEGFORMER_B2_DIR`. It should point to a compatible local configuration and pretrained-weight directory. The actual checkpoints are not distributed here.

### Windows PowerShell

```powershell
$env:SDPNET_SEGFORMER_B2_DIR = "D:\models\mit-b2"
```

## Data and checkpoints

The original raster data and trained project checkpoints are excluded. Before attempting full reproduction, obtain the datasets from their official sources, verify their terms of use, create the exact source-region protocols, and provide the source initialization checkpoints referenced by the scripts. Do not commit raw data, target labels, checkpoints, or pretrained weights to this repository unless redistribution rights and the supervisor’s approval are confirmed.

## License

No software license is included. The repository being public does not by itself grant permission to reuse, modify, or redistribute the code. The authors should select and add a license after confirming ownership and supervisor approval.

## Citation

Please cite the associated SDPnet paper once its bibliographic information is finalized. The manuscript’s author and publication metadata are intentionally not duplicated here because they remain under supervisor review.

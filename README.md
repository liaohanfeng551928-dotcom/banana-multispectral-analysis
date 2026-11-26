# Banana Multispectral Analysis Code

Analysis code for the study "Smartphone-Attachable Visible Multispectral Imaging for
Cross-Site Shelf-Life Prediction and Peel Darkening Monitoring in Bananas".

## Contents

**Data processing (root)**
- `seg_core.py` - fruit-body segmentation (region of interest, Omega)
- `white_core.py` - white-reference panel mask
- `spot_core.py` - baseline dark-spot detector (difference-of-Gaussians + brown index)
- `roi_final.py` - BSQ cube loading, false-colour RGB and luminance
- `run_all_v2.py` - writes the ROI mask/overlay for every side and the per-image white rows
- `build_features.py` - white-reference correction, named indices and ND/ratio families -> feature tables

**Environment and endpoints**
- `env_dd.py` - accumulated temperature (degree-days, 13 degC base)
- `recolor.py` - objective peel colour grade (1-7) from white-corrected RGB
- `events_clean.py` - quality endpoint and data-cleaning rules
- `survival_stats.py` - Kaplan-Meier and log-rank test
- `stats_tests.py` - group comparisons and repeatability
- `annotate_destructive.py` - destructive-sampling quality flags

**Dark-spot segmentation (spot_model/)**
- `build_dataset.py` - builds the per-pixel feature/label dataset from manual masks
- `unet.py` - pure-NumPy U-Net (CPU reference implementation)
- `train_torch.py` - GPU (PyTorch) U-Net training
- `train_unet.py` - NumPy U-Net training (CPU)
- `mlc_eval.py` - maximum-likelihood classification baseline
- `predict_all.py` - predicts dark spots for all 2,134 sides
- `integrate_unet_events.py` - merges U-Net dark-spot coverage and rebuilds the endpoint
- `make_predictions_vis.py` - overlay figures

**Outputs**
- `make_excel.py` - builds the Excel workbook
- `make_figs.py`, `make_figs2.py`, `make_fig_chilling.py`, `make_fig_recolor.py`,
  `make_spot_examples.py` - figures

**Annotation tool (annotate/)**
- `annotate_spots.py` - Tkinter GUI for manual dark-spot labelling
- `raster.py` - mask I/O and drawing primitives
- `build_list.py` - builds the annotation list

## Dependencies

See `requirements.txt`. Python 3.10+; PyTorch (CUDA optional) is only required by
`spot_model/train_torch.py` and `spot_model/predict_all.py`.

## Run order

1. `run_all_v2.py` -> ROI masks and white rows
2. `build_features.py` -> feature tables
3. `env_dd.py`, `recolor.py`, `events_clean.py`, `survival_stats.py`, `stats_tests.py`, `annotate_destructive.py`
4. `spot_model/build_dataset.py` -> `spot_model/train_torch.py` -> `spot_model/predict_all.py` -> `spot_model/integrate_unet_events.py`
5. `make_figs*.py`, `make_excel.py`

Paths are resolved relative to each script's directory (`HERE`/`PARENT`); the data tree is
read from the configured root and outputs are written to `final/`.

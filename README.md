# Olive leaf image analysis

Notebooks, scripts and result tables for three pieces of work on olive leaf images: lesion segmentation for peacock
spot severity, the preparation of its leaf and lesion masks, and an audit of duplicate leaves across public olive leaf
datasets.

## Layout

| Folder | Contents |
| --- | --- |
| `peacock_severity/notebooks/second_run_validation/` | One executed notebook per model (A U-Net from scratch · C ResNet-34 U-Net, ImageNet · D DINOv2 frozen · E SigLIP2 frozen · F SegFormer-B2 · G Qwen3-VL vision encoder frozen): 5-fold CV and cross-source tests, 3 seeds. `output/` holds the per-leaf predictions and result tables |
| `peacock_severity/notebooks/first_run_single_split/` | Executed notebooks of the initial single 70/15/15 split (A, B vs C, D) used to fix hyperparameters |
| `peacock_severity/analysis/` | `make_figures.py`: summary tables across models and severity bins, written to `figures/` |
| `peacock_severity_data/` | Scripts that select the leaves (`annotation/prepare_*.py`), build the masks, split files and cross-validation folds (`prepare_data.py`, `make_sources.py`, `make_folds.py`) and compare the blind re-annotation (`annotation/compare_reannotation.py`); `annotation/protocol.md` is the annotation protocol. The masks themselves are on Zenodo, doi:10.5281/zenodo.25123262 |
| `benchmark_audit/notebooks/` | Notebooks 01–11 (run on Kaggle; 04 and 05 locally), in order: file manifest, leaf descriptors, candidate pairs and scores, threshold curve, results by tier, reproduction of a published model, shortcut controls, frozen-feature probe, leakage tests, longer training, a published training recipe with and without copies |
| `benchmark_audit/splits/` | Leaf groups and grouped folds for four datasets (Uğuz, Diker, Tacna, "Zeytin_224x224_Augmented"): use these to split without the same leaf on both sides |
| `benchmark_audit/labelling/` | 132 candidate pairs labelled blind by two labellers, each labeller's labels and the merged labels |

## Running

The notebooks ran on Kaggle and read the datasets from `/kaggle/input`; outside Kaggle, set the path variables at the
top of each notebook and script. `peacock_severity/analysis/make_figures.py` needs Python 3 with numpy, pandas,
matplotlib, Pillow and scipy, and the leaf and lesion mask dataset unpacked in
`peacock_severity_data/olive_peacock_masks/`.

No source photographs are stored here; the audited datasets are public on GitHub, Kaggle and Roboflow.

## Licence

Code: MIT (`LICENSE`). Result tables, split files and labels: CC BY 4.0.

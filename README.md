# MIST: Multimodal Survival Prediction with Genomic-Guided Histology Attention

**MICCAI COMPAYL Workshop 2026**

Muhammet Sami Yavuz<sup>1,2</sup> · Sabri Mustafa Kahya<sup>3</sup> · Richard R. Chen<sup>4</sup> · Jana Lipkova<sup>5,†</sup> · Benedikt Wiestler<sup>1,2,†</sup>

<sup>1</sup>AI for Image-Guided Diagnosis and Therapy, School of Medicine and Health, Technical University of Munich (TUM) &nbsp;·&nbsp;
<sup>2</sup>Munich Center for Machine Learning (MCML) &nbsp;·&nbsp;
<sup>3</sup>Technical University of Munich (TUM) &nbsp;·&nbsp;
<sup>4</sup>University of California, Irvine &nbsp;·&nbsp;
<sup>5</sup>Dept. of Pathology & Biomedical Engineering, University of California, Irvine
&nbsp;·&nbsp; <sup>†</sup>Shared senior authorship

Contact: [sami.yavuz@tum.de](mailto:sami.yavuz@tum.de)

<p align="center">
  <img src="assets/mist-fig-miccai.jpg" alt="MIST architecture overview" width="850">
</p>

## Abstract

Multimodal survival models can combine complementary prognostic information from whole-slide images and genomic profiles, but effective fusion remains challenging amid external cohort shift and computational complexity. To address these challenges, we propose **MIST**, **m**ult**i**modal **s**urvival predic**t**ion with genomic-guided histology attention. MIST represents genomic features as tokens and allows them to query compact foundation-model-derived histology context tokens before survival prediction. This design enriches molecular information with histology context rather than merging separately encoded modalities only at the final stage. Training combines discrete-time survival prediction with genomic feature masking, WSI dropout, and paired WSI–genomics contrastive alignment. Across four external evaluations in colon, renal, lung, and glioblastoma cohorts, MIST improves external C-index over standard fusion baselines in the primary comparisons. These results support genomic-guided histology attention as a compact and effective strategy for multimodal oncology outcome prediction. Our code is available at [https://github.com/samiyavuuz/MIST](https://github.com/samiyavuuz/MIST).

## Method

MIST embeds genomic features as tokens **E**, projects TITAN (Ding et al., *Nature Medicine* 2025) slide-level WSI embeddings into compact histology context tokens **C**, and passes a `[CLS]` token, a WSI summary token **w**, and histology-enriched genomic tokens **E**<sup>hist</sup> through a Transformer encoder for discrete-time survival prediction:

- **Genomic-guided cross-attention** — genomic tokens **E** query over histology context tokens **C** (keys/values), producing histology-enriched genomic tokens **E**<sup>hist</sup>
- **Variable-rate masking (VRM)** — exact-*k* genomic feature masking, `k ~ Uniform{0, …, ⌊0.5·d⌋}`
- **WSI dropout** — the whole WSI representation is dropped with probability *p* during training
- **Paired InfoNCE alignment** — a symmetric contrastive loss between the survival `[CLS]` representation and the TITAN WSI embedding

See the [OpenReview submission](https://openreview.net/forum?id=0WoZYerMW2) for the full method description, ablations, and results. The link to the camera-ready version will be provided once available.

## Results

Held-out external test C-index (mean over 5 folds) against the strongest fusion/unimodal baselines. See Table 2 of the paper for the full comparison (6 fusion baselines — 3 base + 3 mask-aware variants — tAUC, and the paired-cohort control).

| Cohort | Best baseline | **MIST** |
|---|---|---|
| COAD → CPTAC | 0.612 (Co-Attn-M) | **0.669** |
| GBM → German | 0.568 (Bilinear-M) | **0.584** |
| KIRC → CPTAC | 0.627 (WSI-only) | **0.646** |
| LUSC → US | 0.545 (WSI-only) | **0.571** |

## Installation

```bash
conda env create -f env.yml
conda activate mist
```


## Data

MIST expects three inputs per cancer type. This repository does not ship any patient-level data (genomic/clinical CSVs or slide-derived embeddings). Each input must be reconstructed from its source as described below.

All four cancer types — COAD, KIRC, LUSC, GBM — are developed on TCGA. COAD and KIRC are externally tested on CPTAC, both public cohorts. LUSC is externally tested on a private US cohort, and GBM on a private German cohort. We do not have permission to redistribute either private cohort. This release ships driver scripts for the COAD/KIRC (→ CPTAC) cohorts only.

- **Genomic + clinical CSVs** — `dataset_csv/<cancer_type>/<task>.csv`, resolved automatically from `--cancer_type`/`--task`. We source mutation and CNV features from the [LinkedOmics data portal](https://www.linkedomics.org/) (Vasaikar et al., *Nucleic Acids Research* 2018, [10.1093/nar/gkx1090](https://doi.org/10.1093/nar/gkx1090)), and clinical/survival fields from the [CPTAC Data Portal](https://proteomics.cancer.gov/data-portal) for the external cohorts. One row per slide, with `subject_id`, `slide_id`, survival time, censorship, and per-gene mutation/CNV columns, loaded by [`datasets/dataset_survival.py`](datasets/dataset_survival.py).
- **Cross-validation splits** — [`splits/<cancer_type>/<which_splits>/`](splits), 5-fold train/val/test patient ID lists. The folder name must match `--which_splits` (e.g. `5foldcv4KIRC_CPTAC_b_mist`).
- **TITAN WSI embeddings** — `--mist_data_dir`, pre-extracted 768-d slide-level embeddings (`data.npy`/`filenames.npy` per cohort, loaded by [`datasets/dataset_survival.py`](datasets/dataset_survival.py)). Extract these with [TITAN](https://github.com/mahmoodlab/TITAN) (Ding et al., *Nature Medicine* 2025) from raw WSIs — TCGA diagnostic slides via the [GDC Data Portal](https://portal.gdc.cancer.gov/), CPTAC slides via [TCIA](https://www.cancerimagingarchive.net/) (`CPTAC-CCRCC`, `CPTAC-COAD` collections). MIST does not extract features itself.

Contact the authors regarding access to the private German/US cohorts.


## Usage

### Train + evaluate

Each script is self-contained (no CLI args beyond `CUDA_VISIBLE_DEVICES`) and trains/evaluates every fold/cohort combination for its experiment family, seed 0, on the two public cohorts (KIRC→CPTAC, COAD→CPTAC):

```bash
CUDA_VISIBLE_DEVICES=0 bash mist_main.sh 2>&1 | tee logs/mist_main.log
```
MIST main results (Table 2). Writes checkpoints to `results_compayl/` and fold-wise predictions to `eval_compayl/`.

```bash
CUDA_VISIBLE_DEVICES=0 bash mist_baselines.sh 2>&1 | tee logs/mist_baselines.log
```
Fusion baselines (Concat, Bilinear, Co-Attn, mask-aware variants) and unimodal controls (genomics-only, WSI-only). Writes to `results_compayl_baselines/`, `results_compayl_unimodal/`, `eval_compayl_baselines/`, `eval_compayl_unimodal/`.

```bash
CUDA_VISIBLE_DEVICES=0 bash mist_ablations.sh 2>&1 | tee logs/mist_ablations.log
```
Component ablations on KIRC-CPTAC (Table 3): full MIST, no InfoNCE, no WSI dropout, no VRM, no histology cross-attention. Writes to `results_ablation/kirc_cptac/`, `eval_ablation/kirc_cptac/`.

See [`example_single_run.sh`](example_single_run.sh) for a minimal single-run example (MIST on KIRC, TCGA → CPTAC) using `main.py`/`eval.py` directly, matching what `mist_main.sh` runs internally. Run `python main.py --help` / `python eval.py --help` for the full flag reference.

### Survival analysis (KM curves, C-index)

After `mist_main.sh` (or any run writing to an `eval_compayl`-style directory) finishes, `analyze_mist_survival.py` aggregates the five per-fold prediction files into a per-patient risk score, then reports patient-level C-index (with a bootstrap 95% CI) and a Kaplan-Meier/log-rank high- vs. low-risk split per cohort:

```bash
python analyze_mist_survival.py --eval-dir eval_compayl --seed s0 --out-dir analysis_mist
```

Run `python analyze_mist_survival.py --help` for the full flag reference. Outputs go to `<out-dir>/tables/` (per-patient risk CSVs, `mist_survival_stats.csv`/`.tex`) and `<out-dir>/km_plots/` (one KM curve PDF per cohort).

## Citation

The bibtex citation for this study will be here soon.

## License

This project is licensed under the [MIT License](LICENSE).

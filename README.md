# Liana

[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.24.776674-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.12.24.776674v1)

**Liana** is a deep learning framework for inferring marginal genealogical tree sequences along recombining chromosomes from population genetic alignments. It combines row-wise continuous wavelet transforms (CWT), 1D sequence convolutions, $K$-nearest-neighbor `GATv2Conv` graph blocks augmented with global multi-head self-attention, and hyperbolic (Minkowski / Lorentz) leaf embeddings with a per-site log-scale head to predict pairwise TMRCAs at every segregating site.

> **Preprint:** Dylan D. Ray & Daniel R. Schrider, *"Liana: A flexible machine learning framework for estimating genome-wide genealogies using wavelets and graph convolution"*, bioRxiv (2026).  
> https://www.biorxiv.org/content/10.64898/2026.12.24.776674v1

---

## Overview

### Input Representation & Architecture

Each haploid genome is transformed across $S$ log-spaced Shannon wavelet scales and stacked with the raw genotype alignment and Watterson-scaled inter-SNP distances into a 3D input tensor $(S+2, N_h, L)$:

<p align="center">
  <img src="docs/figures/input_tensor.png" alt="Liana 3D input tensor schematic" width="92%">
</p>

The input tensor is processed by a 3-level `ConvGCN` U-Net backbone (combining $1 \times 3$ sequence convolutions, Lorentz-distance KNN `GATv2Conv` graph layers, and gated global multi-head self-attention across haplotypes), followed by a bidirectional LSTM and Lorentz embedding + per-site scale head:

<p align="center">
  <img src="docs/figures/architecture.png" alt="Liana model architecture" width="92%">
</p>

### Benchmark & Empirical Highlights

Across neutral, migration, positive selection, and *D. melanogaster* priors, Liana achieves substantial error reductions over Relate and matches or outperforms SINGER on most metrics while running orders of magnitude faster than MCMC:

<p align="center">
  <img src="docs/figures/combined_results_improvement.png" alt="Benchmark error improvement over Relate and SINGER" width="92%">
</p>

Applied to 32 haploid *D. melanogaster* genomes from DPGP3 (chromosome arms 2L, 2R, 3L, and 3R with empirical missingness), Liana recovers a realistic historical $N_e(t)$ trajectory and closely matches the empirical folded site frequency spectrum (SFS):

<p align="center">
  <img src="docs/figures/dros_Ne.png" alt="Inferred D. melanogaster Ne(t) and SFS comparison" width="92%">
</p>

---

## Installation

Liana depends on **`popgenml`** (including PyTorch, PyTorch Geometric, the Rust `pgml` wavelet extension, and external population genetics binaries such as `msprime`, `discoal`, `SLiM`, `Relate`, and `SINGER`).

### Option A: Docker (Recommended)

The easiest way to run Liana is inside the prebuilt `popgenml` container hosted on GitHub Container Registry, which already includes Python 3.10, PyTorch, PyTorch Geometric, Rust/Cargo, `popgenml`, `SLiM`, `Relate`, `SINGER`, and `discoal`:

* **GPU (CUDA 12.4):** `ghcr.io/schriderlab/popgenml:latest`
* **CPU-only:** `ghcr.io/schriderlab/popgenml:cpu`

```bash
# 1. Clone Liana on the host
git clone https://github.com/SchriderLab/liana.git
cd liana

# 2. Pull and start the container with Liana mounted
# GPU (requires NVIDIA Container Toolkit):
docker pull ghcr.io/schriderlab/popgenml:latest
docker run --rm -it --gpus all \
  -v "$(pwd):/workspace/liana" -w /workspace/liana \
  ghcr.io/schriderlab/popgenml:latest

# Or CPU-only:
docker pull ghcr.io/schriderlab/popgenml:cpu
docker run --rm -it \
  -v "$(pwd):/workspace/liana" -w /workspace/liana \
  ghcr.io/schriderlab/popgenml:cpu
```

Inside the container, install Liana (and optionally build the Rust `tsq_builder`):

```bash
pip install --no-build-isolation -e .

# Optional: build the Rust tree-sequence builder for empirical VCF inference
(cd lib && cargo build --release)
```

### Option B: Local Conda Environment

#### 1. Environment Setup (`popgenml`)
Follow the local Conda installation instructions in the `popgenml` repository first:
> **https://github.com/SchriderLab/popgenml/**

#### 2. Install Liana
With your `popgenml` environment activated:

```bash
git clone https://github.com/SchriderLab/liana.git
cd liana
pip install --no-build-isolation -e .
```

This installs five CLI entry points:
* `liana_simulate` (`liana.cli.simulate`)
* `liana_train` (`liana.cli.train`)
* `liana_calibrate` (`liana.cli.calibrate`)
* `liana_benchmark` (`liana.cli.benchmark`)
* `liana_apply` (`liana.cli.apply`)

#### 3. (Optional) Build the Rust Tree-Sequence Builder
For fast tree reconstruction from `liana_apply` binary predictions on large empirical VCFs:

```bash
cd lib
cargo build --release
```

This produces `lib/target/release/tsq_builder`.

---

## Usage

### 1. Simulate Training and Evaluation Datasets

Simulations are configured via `.ini` prior files (see `configs_final/` for examples) and written to compressed LMDB databases.

**Single job:**
```bash
# Training simulations (msprime)
liana_simulate \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_train \
  --n_replicates 100 \
  --job_id 0

# Evaluation simulations (pass --eval to store ground-truth tree sequences)
liana_simulate \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_eval \
  --n_replicates 100 \
  --job_id 0 \
  --eval

# Positive selection simulations using discoal
liana_simulate \
  --ifile configs_final/seln.ini \
  --odir sims/seln_eval \
  --n_replicates 100 \
  --job_id 0 \
  --discoal \
  --eval
```

**Batch submission (SLURM or local sequential execution):**
```bash
# Submit multiple parallel jobs to SLURM
python SLURM/simulate.py \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_train \
  --n_jobs 20 \
  --n_replicates 50 \
  --mem 32G

# Run the same jobs locally one by one
python SLURM/simulate.py \
  --ifile configs_final/neutral/cheby.ini \
  --odir sims/cheby_train \
  --n_jobs 4 \
  --n_replicates 25 \
  --eval \
  --local
```

---

### 2. Train a Model

Point `liana_train` at a directory of simulated `.lmdb` databases (automatically split 90% train / 10% validation). Model hyperparameters (`arguments.json`), normalization statistics (`stats.npz`), training logs (`losses.csv`), and best weights (`best_model.pth`) are saved to `--odir`.

**Single GPU:**
```bash
liana_train \
  --idir sims/cheby_train \
  --odir models/cheby_model \
  --n 16 \
  --size 512 \
  --batch_size 4 \
  --n_batch 3 \
  --lr 1e-4 \
  --epochs 100 \
  --k 11 \
  --embed_dim 32 \
  --dist lorentz
```

**Variable sample-size training (recommended for generalizing across sample sizes):**
```bash
liana_train \
  --idir sims/cheby_train \
  --odir models/cheby_var_n \
  --min_haps 4 \
  --max_haps 32 \
  --size 512 \
  --batch_size 4 \
  --n_batch 3 \
  --epochs 100
```
* `--min_haps` / `--max_haps` specify the range in **haploids** (sampled per batch during training; validation is evaluated deterministically on the first `max_haps` haploids).
* Use `--two_pop` for two-population migration priors, `--masks <dir>` to apply empirical missing-data masks (`.npz`), and `--weights <path> --recompute_means` to fine-tune from an existing checkpoint.

**Multi-GPU (DistributedDataParallel via `torchrun`):**
```bash
torchrun --nproc_per_node=4 -m liana.cli.train \
  --idir sims/cheby_train \
  --odir models/cheby_ddp \
  --min_haps 4 \
  --max_haps 32 \
  --size 512 \
  --batch_size 4 \
  --n_batch 3 \
  --epochs 100
```

---

### 3. (Optional) Post-Training Variance-Matching Calibration

Under MSE training in log-TMRCA space, a well-trained neural network approximates the conditional mean $\mathbb{E}[\log D \mid X]$, whose marginal variance is strictly smaller than $\mathrm{Var}(\log D)$ by the law of total variance. This shrinkage compresses the dynamic range of shallow vs. deep coalescences and can distort downstream branch-length summaries such as the implied site frequency spectrum (SFS).

`liana_calibrate` fits a two-parameter global affine map in log-TMRCA space using **held-out simulated replicates from the same prior** (zero leakage from empirical data):

$$
\widehat{\log D}_{\mathrm{cal}} = a\,\widehat{\log D} + b, \qquad a = \frac{\sigma_{\mathrm{true}}}{\sigma_{\mathrm{pred}}}, \qquad b = \mu_{\mathrm{true}} - a\,\mu_{\mathrm{pred}}
$$

It writes `calibration.json` alongside `best_model.pth`. Because $a > 0$ is strictly monotone and applied uniformly across all pairs at each site, UPGMA tree topologies are preserved identically.

```bash
liana_calibrate \
  --weights models/liana_dros_masked/best_model.pth \
  --idir sims/dros_eval \
  --n_replicates 20 \
  --n_haps 32 \
  --size 512 \
  --stride 256
```

* When `calibration.json` is present in the weights directory, `liana_apply` automatically loads and applies it (pass `--no_calibrate` to disable, or `--calibration <path>` to specify a different file).
* Pass `--calibrate` (or `--calibration <path>`) to `liana_benchmark` to evaluate calibrated predictions.

---

### 4. Benchmark Against Relate and SINGER

`liana_benchmark` evaluates a trained model alongside Relate and/or SINGER on `--eval` LMDB datasets and writes per-replicate metrics (runtime, peak RAM/VRAM, Kendall-Colijn distance, Robinson-Foulds distance, RMS log-coalescence time error, symmetric KL divergence, breakpoint Chamfer distance, and signed tree-count error) to a CSV file.

```bash
# Benchmark Liana against both Relate and SINGER at n = 16 diploids
liana_benchmark \
  -i sims/cheby_eval \
  -o eval_results/cheby_n16.csv \
  -w models/cheby_model/best_model.pth \
  --n 16 \
  -b all

# Benchmark against Relate only (or 'singer' for SINGER only)
liana_benchmark \
  -i sims/seln_eval \
  -o eval_results/seln_n16.csv \
  -w models/cheby_model/best_model.pth \
  --n 16 \
  -b relate
```

Useful flags:
* `--n <int>`: number of diploid pairs to evaluate on (downsamples larger simulated alignments automatically).
* `--two_pop`: sample equal numbers of diploids from each population when downsampling.
* `--haploid`: pass when evaluating haploid data.
* `-n / --n_samples <int>`: cap the number of replicates processed per LMDB.
* `--skip_liana`: run only the baseline tool(s).

For cluster runs, see `SLURM/benchmark.py`.

---

### 5. Apply to Empirical VCF Files

To infer marginal trees on a BGZF-compressed VCF file:

```bash
# 1. Stream pairwise distance predictions to a binary file
liana_apply \
  --weights models/liana_dros_masked/best_model.pth \
  --vcf input.vcf.gz \
  --ofile predictions.bin \
  --target_ind 32 \
  --L 23000000 \
  --window_size 2000000

# 2. Reconstruct smoothed marginal Newick trees with the Rust builder
./lib/target/release/tsq_builder \
  --vcf input.vcf.gz \
  --bin predictions.bin \
  --output tree_sequence_regions.tsv \
  --target-ind 32
```

---

## Testing

To verify equivalence between the `liana_apply` + `tsq_builder` pipeline and `liana_benchmark` (`liana.liana`):

```bash
python tests/test_equivalence.py --cpu
python tests/test_calibrate.py
```

---

## Citation

If you use Liana in your research, please cite our preprint:

```bibtex
@article{ray2026liana,
  title={Liana: A flexible machine learning framework for estimating genome-wide genealogies using wavelets and graph convolution},
  author={Ray, Dylan D and Schrider, Daniel R},
  journal={bioRxiv},
  year={2026},
  doi={10.64898/2026.12.24.776674},
  url={https://www.biorxiv.org/content/10.64898/2026.12.24.776674v1}
}
```

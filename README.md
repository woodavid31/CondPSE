# CondPSE

Code for **CondPSE: A Polynomial-Filtered Structural Encoder with Conditional Modulation for Graphs**.

## Setup

```bash
conda env create -f env.yaml --solver libmamba
conda activate condpse
```

## Pretrain

```bash
bash scripts/pretrain_condpse.sh
```

## Downstream

```bash
bash scripts/run_csl_exp.sh
bash scripts/run_molecular.sh
```

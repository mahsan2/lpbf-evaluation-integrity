# lpbf-evaluation-integrity

Code, results, and manuscript for:

**"Offset-dominated versus structure-dominated domain shift determines
whether recalibration or retraining wins: a pre-transfer diagnostic
validated across geometry, alloy, and machine in laser powder bed fusion"**

Md Manjurul Ahsan, University of Oklahoma. Submitted to the Journal of
Manufacturing Systems.

## The core claim
When a machine-learned surrogate must be adapted to a new part geometry,
alloy, or machine, the offset fraction of its zero-shot residuals,
phi = Bias^2 / MSE, measured on a five-coupon pilot lot, predicts whether
affine recalibration or training-set augmentation is the better adaptation
lever. Validated on 20 transfer cases across three public datasets and
three physically distinct transfer axes: 17/20 correct lever selections
(permutation p = 0.033).

## Repository layout
- `manuscript/` — the submitted LaTeX source, compiled PDF, and cover letter
- `code/` — analysis scripts (protocol gradient, null control, shift
  diagnostics, few-shot recovery, alloy transfer, conformal calibration,
  measurement-method and scaling experiments)
- `results/` — CSVs behind every table and figure, including `unify.csv`
  (the 20-case table the paper's central result is built from)
- `figures/` — the framework diagram (Fig. 1) and the offset-fraction
  scatter plot (Fig. 2)
- `compute_offset_rule.py` — standalone script that reproduces every
  number in Section 3.1-3.2 (rho, p-values, rule accuracy, permutation
  tests) directly from `results/unify.csv`

## Datasets (public, download separately)
- LPBF relative-density corpus: Barrionuevo GO, La Fe-Perdomo I,
  Ramos-Grez JA. Sci Data 2025;12:375.
  https://github.com/GermanOmar/data_LPBF
- 316L melt-pool morphology, five LPBF machines.
  https://github.com/MAMCEMeltPool/316L-Melt-Pool-Morphology-Dataset

## Reproduce
```
pip install -r requirements.txt
python compute_offset_rule.py
```
This regenerates the Spearman correlation, both permutation tests, and the
rule-accuracy count reported in the paper, with the seed (20260821) fixed
throughout.

## Citation
If you use this code or the diagnostic, please cite the paper above
(citation details to be updated at acceptance).

## License
MIT (see LICENSE).

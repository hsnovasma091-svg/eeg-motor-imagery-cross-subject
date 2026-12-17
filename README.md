# Cross-Subject Generalization in Motor Imagery EEG Decoding

How well do EEG decoders work on people they have never seen, and does a simple label-free alignment help?

This project compares CSP+LDA, a Riemannian tangent-space classifier and EEGNet on left- versus right-hand motor imagery from 50 subjects of the [PhysioNet EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P). All models are tested with leave-one-subject-out (LOSO) validation.

**Author:** Sema Hesenova

## Main results

LOSO accuracy, mean ± standard deviation across 50 subjects (chance is 0.500):

| Decoder | Without alignment | With Euclidean alignment | p (uncorrected) | Subjects improved |
| --- | --- | --- | --- | --- |
| CSP+LDA | 0.622 ± 0.131 | 0.680 ± 0.161 | 0.0004 | 33/50 |
| Riemann + LogReg | 0.601 ± 0.127 | 0.653 ± 0.159 | 0.0133 | 30/50 |
| EEGNet | 0.614 ± 0.122 (1 seed) | 0.679 ± 0.151 (3 seeds) | 0.0002 | 38/50 |

- Without alignment, the three decoders did not differ significantly.
- Euclidean alignment improved all three by about 5 to 7 percentage points.
- With alignment, EEGNet did not differ significantly from CSP+LDA (Holm p = 0.62) and exceeded the Riemannian classifier (Holm p = 0.0053).
- The expected contralateral lateralization at C3/C4 was present in 37/50 subjects (mu) and 42/50 (beta), both p < 0.0001.
- Subjects with clearer lateralization were decoded more accurately (Spearman rho = 0.31 to 0.58).

![Lateralization scores](results/figures/lateralization.png)

## Method

- **Data:** subjects 1 to 50, imagined left and right fist, about 45 trials per subject
- **Preprocessing:** 8-30 Hz band-pass, epochs from 0.5 to 3.5 s after the cue, 17 channels around motor cortex
- **Evaluation:** LOSO, with no labels from the test subject used in training or alignment
- **Statistics:** Wilcoxon signed-rank tests paired by subject, with Holm correction where stated

Euclidean alignment uses the unlabeled trials of the test subject, so it is unsupervised adaptation and not zero-shot decoding.

## How to reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Preprocess the data. MNE downloads it from PhysioNet automatically, so list every subject from 1 to 50:

```
python -m src.preprocess --subjects 1 2 3 ... 50
python -m src.check_data
```

Then run the experiments in this order:

| Command | What it does |
| --- | --- |
| `python -m src.baseline_csp_lda` | CSP+LDA, within-subject and LOSO |
| `python -m src.baseline_riemann` | Riemannian classifier, within-subject and LOSO |
| `python -m src.alignment_experiment` | Both classical decoders with and without alignment |
| `python -m src.eegnet_loso` | EEGNet without alignment, seed 42 |
| `python -m src.eegnet_loso --ea` | EEGNet with alignment, seed 42 |
| `python -m src.eegnet_loso --ea --seed 1` | Same, seed 1 |
| `python -m src.eegnet_loso --ea --seed 2` | Same, seed 2 |
| `python -m src.final_comparison` | Averages the seeds and runs the final tests |
| `python -m src.interpret` | C3/C4 lateralization and CSP maps |
| `python -m src.plot_lateralization` | Figure 1 of the report |
| `python -m src.correlation_analysis` | Lateralization versus decoding accuracy |

EEGNet runs on a CPU but can take from one to several hours per run.

## Limitations

- One dataset, with about 45 trials per subject.
- EEGNet with alignment used three seeds, but EEGNet without alignment only one.
- The time window, channel set and sample size were explored on the same data.
- No artifact removal was applied, and the features learned by EEGNet were not analyzed.
- These accuracies are too low for practical or clinical use.

## References

- Schalk, G. (2009). EEG Motor Movement/Imagery Dataset. PhysioNet. https://doi.org/10.13026/C28G6P
- Lawhern, V. J., et al. (2018). EEGNet. *Journal of Neural Engineering*, 15(5), 056013. https://doi.org/10.1088/1741-2552/aace8c
- He, H., & Wu, D. (2020). Euclidean space data alignment. *IEEE Transactions on Biomedical Engineering*, 67(2), 399-410. https://doi.org/10.1109/TBME.2019.2913914
- Barachant, A., et al. (2012). Riemannian geometry for BCI. *IEEE Transactions on Biomedical Engineering*, 59(4), 920-928. https://doi.org/10.1109/TBME.2011.2172210

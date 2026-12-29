# ENI-BCI-Resilience: Reproducible Benchmark of Cross-Covariance Waveform Reconstruction for Fault-Tolerant Spiking BCIs

A strict zero-leakage experimental benchmark evaluating **Associative Entropic Neuro-Interface (ENI-CSP-SNN)** — a zero-shot fault-tolerant decoding pipeline for EEG-based Brain-Computer Interfaces (BCIs) under severe sensor degradation (up to 50% simultaneous random channel failure).

## Overview
Wearable BCIs and neuroprosthetics frequently suffer from electrode detachment, sweat-induced impedance drift, and high-amplitude motion artifacts. Standard spatial filters such as **Common Spatial Patterns (CSP)** paired with **Leaky Integrate-and-Fire (LIF) Spiking Neural Networks** degrade rapidly to chance level (`~50.0%` for binary motor imagery) when half of the sensor array fails.

This repository provides a reproducible benchmark testing whether **blind calibration-calibrated variance fault detection** combined with **Linear Minimum Mean-Square Error (LMMSE) waveform reconstruction** from surviving electrodes improves motor imagery decoding accuracy without retraining (`Zero-Shot Fault Recovery`), alongside a rigorous statistical evaluation of its limitations.

## Experimental Protocol (Strict Zero-Leakage Benchmark)
1. **Dataset:** PhysioNet EEG Motor Movement/Imagery Dataset (`EEGBCI`, $N=10$ subjects, 8 central motor cortex channels `C3..Cz..C4`, 8–30 Hz mu/beta band).
2. **Session-to-Session Calibration:** The first 60% of trials per subject are used strictly for calibration (fitting CSP filters, computing baseline channel variance thresholds $\sigma^2_{cal}$, noise scaling $\sigma_{cal}$, and estimating the healthy cross-covariance matrix $C_{mean}$); the remaining 40% serve as unseen test trials.
3. **Randomized 50% Channel Failure:** At each corruption severity ($0\%$ to $100\%$), 4 out of 8 electrodes are randomly corrupted per subject/trial with high-amplitude noise scaled to calibration channel standard deviation.
4. **Models & Baselines Compared:**
   - `Std CSP-SNN`: Standard CSP + temporal LIF Spiking Neural Network ($T=25$ steps) trained on clean CSP features without fault handling.
   - `Zero-Mask`: Shared blind variance outlier detection ($\sigma^2 > 2.5 \cdot \sigma^2_{cal}$) followed by zero-imputation prior to CSP projection.
   - `Ch-Dropout`: LIF-SNN (`m_drop`) trained with 25% random feature dropout on CSP components; evaluated on the exact same unmitigated corrupted CSP features (`F_std`) at test time.
   - `Associative ENI-CSP`: Shared blind variance outlier detection followed by LMMSE cross-covariance waveform reconstruction from surviving electrodes prior to CSP projection.

## Benchmark Results
![Benchmark Results](eni_csp_final_benchmark.png)

*Values reported as `Mean ± SD (%)` across $N=10$ subjects; `c1%` denotes mean predicted Class 1 share; two-sided paired Wilcoxon signed-rank test compares `ENI-CSP` against `Zero-Mask`.*

| 4/8 Failure Severity | Std CSP-SNN (`c1%`) | Zero-Mask (`c1%`) | Ch-Dropout (`c1%`) | Associative ENI-CSP (`c1%`) | Wilcoxon $p$ (`ENI` vs `Mask`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0% (Healthy)** | 60.8 ± 7.9% (25%) | 60.0 ± 7.6% (25%) | 59.4 ± 11.9% (22%) | 59.7 ± 7.5% (24%) | $p = 1.0000$ |
| **12%** | 49.7 ± 3.6% (40%) | 49.7 ± 3.6% (40%) | 49.4 ± 3.5% (41%) | 49.2 ± 3.9% (40%) | $p = 1.0000$ |
| **25%** | 50.0 ± 3.3% (40%) | 50.0 ± 3.3% (39%) | 50.0 ± 3.3% (40%) | 49.2 ± 4.1% (39%) | $p = 1.0000$ |
| **37%** | 50.0 ± 3.3% (40%) | 49.4 ± 3.9% (27%) | 50.0 ± 3.3% (40%) | **52.8 ± 3.0%** (26%) | $p = 0.1250$ |
| **50%** | 50.0 ± 3.3% (40%) | 51.4 ± 4.3% (52%) | 50.0 ± 3.3% (40%) | **53.6 ± 6.2%** (28%) | $p = 0.8125$ |
| **62%** | 50.0 ± 3.3% (40%) | 51.1 ± 3.1% (33%) | 50.0 ± 3.3% (40%) | **55.3 ± 7.6%** (12%) | $p = 0.2188$ |
| **75%** | 50.0 ± 3.3% (40%) | 50.3 ± 3.2% (45%) | 50.0 ± 3.3% (40%) | **52.2 ± 3.2%** (23%) | $p = 0.4062$ |
| **87%** | 50.0 ± 3.3% (40%) | 49.7 ± 3.8% (45%) | 50.0 ± 3.3% (40%) | **53.3 ± 4.3%** (14%) | $p = 0.1875$ |
| **100%** | 50.0 ± 3.3% (40%) | 51.7 ± 5.0% (22%) | 50.0 ± 3.3% (40%) | **52.8 ± 4.6%** (19%) | $p = 0.5000$ |

## Key Takeaways & Limitations
- **Empirical Trend vs. Statistical Significance:** While `Associative ENI-CSP` exhibits a positive mean accuracy trend over `Zero-Mask` (`+1.1%` to `+4.2%`) and unmitigated baselines (`50.0%`) under moderate-to-severe channel corruption (`37%–100%`), **the improvement is not statistically significant ($p > 0.05$ across all severity levels, minimum $p = 0.1250$ via paired Wilcoxon signed-rank test on $N=10$ subjects)**.
- **Class Prediction Skew & Baseline Collapse:** Under severe noise ($\ge 12\%$), `Std CSP-SNN` and `Ch-Dropout` collapse to constant class-distribution guessing (`50.0 ± 3.3%`, `c1% = 40%`), while `ENI-CSP` exhibits noticeable class prediction skew (`c1%` dropping to `12%–28%`) alongside modest baseline accuracy (`~60%` on healthy trials).
- **Spatial Information Bounds:** Reconstructing 4 of 8 EEG channels via linear cross-covariance remains fundamentally bounded when adjacent sensor pairs fail simultaneously.

## Quickstart
```bash
pip install numpy scipy matplotlib mne scikit-learn
python eni_csp_final.py
```

## Origin
Hypothesis generated via autonomous cross-domain ideation ([Frankenstein-Lab-247](https://github.com)) and validated locally on PhysioNet EEGBCI data.

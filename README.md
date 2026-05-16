# Rainfall Prediction with Grey Wolf Optimizer + Levenberg-Marquardt (GWLM-NARX)

A reproducibility study of the **GWLM-NARX** approach from Mohd, Butt, and Baba (2020): a NARX recurrent neural network whose weights are tuned by Levenberg-Marquardt (local) and whose hyperparameters are tuned by the Grey Wolf Optimizer (global). The original paper reports significant accuracy gains for rainfall prediction on Indian meteorological data; this work attempts to reproduce those results and **honestly reports that the published claims could not be reproduced** despite seven different regularization and optimization fixes.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.x-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-MinMax-F7931E?logo=scikit-learn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-least__squares-8CAAE6?logo=scipy&logoColor=white)
![Reproducibility](https://img.shields.io/badge/Reproducibility-negative%20result-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Motivation

Rainfall prediction is a classic time-series problem where:

- The signal is highly seasonal and noisy
- Linear models (LR, ARIMA) miss the nonlinear dependencies
- Pure gradient-descent on neural networks tends to settle in poor local minima

Mohd et al. proposed combining three components to fix this:

1. **NARX** (Nonlinear Autoregressive with eXogenous inputs) — RNN-style architecture well-suited to time-series prediction
2. **Levenberg-Marquardt (LM)** — hybrid gradient-descent / Gauss-Newton local optimizer that converges fast around a minimum
3. **Grey Wolf Optimizer (GWO)** — population-based metaheuristic that escapes local minima by simulating wolf-pack hunting

The combination is supposed to leverage LM's fast convergence with GWO's global exploration. The paper claims this beats LM-NARX, Linear Regression, W-SAS-MP, and RBF-HPSOGA on rainfall prediction. **This project attempts to reproduce that claim.**

## Method

### Architecture

NARX feedforward network (Keras `Sequential` with `Dense` layers):

| Layer | Width | Activation | Notes |
|-------|-------|-----------|-------|
| Input | 5 | — | 5 lagged values (paper does not specify; chosen empirically) |
| Hidden ×5 | 20 each | ReLU | Per paper |
| Output | 1 | linear | T+1 prediction |

### Training

- **LM weight updates** via `scipy.optimize.least_squares` with Levenberg-Marquardt method
- **GWO hyperparameter search** with 30 wolves over learning rate / regularization weight
- **MSE objective** between predicted and actual normalized rainfall
- 80/20 chronological train/test split, MinMax normalization

### Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Input lags | 5 | Empirical |
| Hidden layers | 5 | Paper |
| Neurons/layer | 20 | Paper |
| Epochs | 50 | Best of {50, 100, 200, 500} |
| Learning rate | 0.01 | Best of {0.1, 0.01, 0.001, 0.0001} |
| GWO wolves | 30 | Best of {5, 15, 30, 50} |
| L2 initial strength | 0.01 | Added to combat local-minimum lock-in |
| L2 decay factor | 0.9 | Added to combat local-minimum lock-in |

## Dataset

| Item | Value |
|---|---|
| Source | [Indian rainfall data (NDSAP)](https://www.data.gov.in/resource/area-weighted-monthly-seasonal-and-annual-rainfall-mm-36-meteorological-subdivisions-1901) |
| Coverage | 36 meteorological subdivisions, all-India + Jammu & Kashmir |
| Range | 1901 – 2015 |
| Records | 4,115 (subdivision × year) |
| Columns | `SUBDIVISION`, `YEAR`, monthly (JAN–DEC), annual, seasonal aggregates (Jan-Feb, Mar-May, Jun-Sep, Oct-Dec) |
| File | `data/datafile.csv` (524 KB) |

The dataset is bundled in the repo so the notebook is fully self-contained.

## Results

### What the paper claims

The original paper reports significant accuracy gains over LM-NARX, Linear Regression, W-SAS-MP, and RBF-HPSOGA. Their hybrid GWLM-NARX is presented as converging faster *and* achieving lower RMSE.

### What I actually observed

Despite implementing the architecture and optimizer combination as described, **the model consistently got stuck in a local minimum at MSE ≈ 0.01196** that I could not escape. Successive iterations show this clearly:

```
Current loss: 0.011967457415276606
Current loss: 0.011967457415276606
Current loss: 0.011967457415832600
Current loss: 0.011967457415116197
Current loss: 0.011967457415906288
...
```

The loss does not change in any meaningful way across iterations — GWO never finds a better basin and LM has already converged to the local minimum.

### Mitigation attempts (in the notebook, all unsuccessful)

| # | Approach | Effect |
|---|----------|--------|
| 1 | Different hyperparameters than the paper | Same local minimum |
| 2 | NARX initialization: `RandomUniform` instead of default | No change |
| 3 | Perturb initial weights before each LM call | No change |
| 4 | L2 regularization on the loss | No change |
| 5 | Adjust LM solver tolerances (`ftol`, `xtol`, `gtol`) | No change |
| 6 | Batch-wise LM optimization | No change |
| 7 | Hybrid: Adam pre-training, then switch to LM | No change |

### Honest conclusion

**The reproducibility study failed.** Either:

- The paper omits a critical implementation detail (initialization, normalization, LM-GWO coupling order)
- The reported accuracy gains are dataset-specific or seed-specific in ways the paper doesn't acknowledge
- The hybrid architecture's added complexity (LM + GWO simultaneously) *increases* the chance of getting trapped in shared local minima rather than escaping them

**Takeaway:** Combining two strong optimizers does not automatically yield a stronger optimizer. For this dataset and architecture, the hybrid model does not deliver the claimed gains, and the increased complexity may actually hurt convergence.

Full discussion is in [`docs/CMP_684_Midterm_Paper.pdf`](docs/CMP_684_Midterm_Paper.pdf).

## Installation

```bash
git clone https://github.com/Msubasi1/Rainfall-Prediction-Grey-Wolf-LM.git
cd Rainfall-Prediction-Grey-Wolf-LM

python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

```bash
jupyter notebook notebooks/CMP_684_Midterm_Paper.ipynb
```

The notebook covers:

1. Data loading and MinMax normalization
2. Lagged-feature construction for NARX
3. NARX model definition in Keras
4. Grey Wolf Optimizer implementation
5. Levenberg-Marquardt weight updates via `scipy.optimize.least_squares`
6. Hybrid GWO + LM training loop
7. Mitigation experiments (7 variants)
8. Result analysis

If running in Colab, upload `data/datafile.csv` when prompted in the data-loading cell.

## Project structure

```
Rainfall-Prediction-Grey-Wolf-LM/
├── notebooks/
│   └── CMP_684_Midterm_Paper.ipynb    # NARX + GWO + LM implementation + mitigations
├── data/
│   └── datafile.csv                   # Indian rainfall 1901-2015 (NDSAP)
├── docs/
│   └── CMP_684_Midterm_Paper.pdf      # Reproducibility report (negative result)
├── requirements.txt
├── LICENSE
└── README.md
```

## References

- R. Mohd, M. A. Butt, M. Z. Baba. *GWLM-NARX: Grey Wolf Levenberg-Marquardt-based Neural Network for Rainfall Prediction.* Data Technologies and Applications, vol. 54, no. 1, pp. 85-102, 2020.
- S. Mirjalili, S. M. Mirjalili, A. Lewis. *Grey Wolf Optimizer.* Advances in Engineering Software, vol. 69, pp. 46-61, 2014.
- S. A. Fayaz, M. Zaman, M. A. Butt. *A hybrid adaptive grey wolf Levenberg-Marquardt (GWLM) and NARX neural network model for the prediction of rainfall.* IJATEE, vol. 9, no. 89, May 2022.
- Dataset: [data.gov.in — Area-Weighted Monthly Rainfall, 36 Meteorological Subdivisions, 1901-2015](https://www.data.gov.in/resource/area-weighted-monthly-seasonal-and-annual-rainfall-mm-36-meteorological-subdivisions-1901)

## Citation

```
Subasi, M. (2025). Reproducibility study of GWLM-NARX for rainfall prediction.
CMP684 midterm paper, Hacettepe University.
```

## Author

**Muhammet Subasi** — Hacettepe University, Department of Computer Engineering

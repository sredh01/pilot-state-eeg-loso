# Pilot State EEG: Cross-Subject Generalization

Course project for Deep Learning (Fall 2026), Texas A&M University-San Antonio. Author: Syrus Redhouse.

## Question
Two recent papers (Nguyen et al. 2025, 2026) report high accuracy classifying pilot attention states
(CA, DA, SS) from EEG on the NASA/Kaggle flight-crew dataset, but neither tests new pilots.
How much of that performance survives leave-one-subject-out and leave-one-crew-out evaluation?
This project rebuilds the data pipeline from the published description, then compares evaluation
protocols on the same models and features. Contribution type: reproduction and extension.

## Status
- [x] Data audit (`notebooks/01_data_audit.ipynb`)
- [x] 1-second windows (`notebooks/02_build_windows.ipynb`), including a test of how the papers' split might have been built
- [x] Feature extraction (`notebooks/03_features.ipynb`)
- [x] Baseline classifier, paper-style splits, LOSO and LOCO (`notebooks/04_baseline.ipynb`)
- [x] Expanded experiments: per-channel features, boosting, protocol comparison, calibration, event labels, per-pilot normalization (`notebooks/05_expandedCPU_experiments.ipynb`)
- [x] CNN-LSTM on raw windows under the same protocols (`notebooks/06_cnn_lstm_gpu.ipynb`)

The papers' reported accuracy (94.1% for the 2025 CNN-LSTM on clean data) has not been reproduced.

## Results
Accuracy on the three experiment classes (CA, DA, SS); chance is about 0.33.

| Features | Model | Random windows (leaky) | Per-pilot chronological | LOCO (9 crews) | LOSO (18 pilots) |
|---|---|---|---|---|---|
| 20 averaged | logistic regression | 0.488 | 0.475 | 0.448 | 0.448 |
| 20 averaged | boosting | 0.597 | 0.552 | 0.439 | 0.434 |
| 120 per-channel | logistic regression | 0.663 | 0.631 | 0.487 | 0.494 |
| 120 per-channel | boosting | 0.867 | 0.779 | 0.474 | 0.472 |
| raw signal (20 channels) | CNN-LSTM | 0.708 | 0.675 | not run | 0.559 |

- Notebook 04 (20 averaged features, logistic regression): 0.481 under the papers' split read as time-ordered, 0.435 read as crew-ordered.
- With shared pilots, stronger features and models help a lot. On unseen pilots they help little.
- On unseen pilots the models are overconfident (per-channel boosting: ECE 0.288, Brier 0.760).
- Event-label classification under LOSO: accuracy 0.642 against a 0.586 majority baseline, macro-F1 0.322.
- Per-pilot z-scoring raises LOSO to about 0.54-0.55. It uses the test pilot's own unlabeled data, so it is a more lenient setup.
- Not tested: why shared-pilot accuracy is so high. One possibility is that each pilot has one recording per experiment, so a model can learn to recognize the recording.
- The CNN-LSTM drops about 12 points from per-pilot to LOSO (0.675 to 0.559), against about 31 for per-channel boosting (0.779 to 0.472). It is better than boosting on unseen pilots and worse on shared ones. LOSO accuracy ranges from 0.187 to 0.749 across pilots, and LOSO uses one seed.

CNN-LSTM details: two Conv1d blocks, one LSTM layer, 15 epochs, no hyperparameter search. Random and per-pilot results are the mean of 3 seeds; LOSO is seed 0 only.

Result tables are in `results/`.

## Data
Kaggle competition "Reducing Commercial Aviation Fatalities" (`train.csv`, 4,867,421 rows, 18 pilots
in 9 crews, 20 EEG channels). The data is not in this repo. Download it with the Kaggle CLI after
accepting the competition rules, and place `train.csv` in a folder linked as `data/`.
The NASA release lists no license; the Kaggle competition rules should be checked before any redistribution.

## Environment
HPRC Launch cluster, JupyterLab on a CPU node (notebook 06 on a GPU node), Python 3.12 in a personal virtualenv.
Packages: pandas, numpy, scipy, scikit-learn, matplotlib, ipykernel (notebook 06 also needs torch).

## Reproducing the results
Run the notebooks in order from the `notebooks/` folder (kernel "Python (pilot)"):

    01_data_audit.ipynb                -> reads ../data/train.csv
    02_build_windows.ipynb             -> writes ../data/windows_X.npy and windows_meta.csv
    03_features.ipynb                  -> writes ../data/features.npy
    04_baseline.ipynb                  -> baseline and paper-style splits, LOSO, LOCO
    05_expandedCPU_experiments.ipynb   -> writes ../results/ (about 45 minutes on 4 CPU cores)
    06_cnn_lstm_gpu.ipynb              -> writes ../results/cnnlstm_*.csv (needs torch and a GPU node; about 3 minutes)

## Known differences from the papers
- The papers state 22 EEG channels; the data file has 20.
- Table 2 of Nguyen et al. (2025) gives a total of 18,888 segments, but its rows sum to 19,008.
  Our windowing gives 18,976.
- The papers do not say how channels become a model input; notebooks 03 and 04 average each
  feature across channels (an approximation), and notebook 05 also uses per-channel features.
- The papers describe a "chronological" split without saying how windows were ordered.
  Notebook 02 tests two possible readings.
- The classes are the three experiments, inferred from the papers' class sizes (not stated in the papers).

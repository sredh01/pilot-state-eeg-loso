# Pilot State EEG: Cross-Subject Generalization

Course project for Deep Learning (Fall 2026), Texas A&M University-San Antonio. Author: Syrus Redhouse.

## Question
Two recent papers (Nguyen et al. 2025, 2026) report high accuracy classifying pilot attention states
(CA, DA, SS) from EEG on the NASA/Kaggle flight-crew dataset, but neither tests new pilots.
How much of that performance survives leave-one-subject-out and leave-one-crew-out evaluation?
This project reproduces the CNN-LSTM baseline as closely as the published description allows,
then changes the evaluation. Contribution type: reproduction and extension.

## Status
- [x] Data audit (`notebooks/01_data_audit.ipynb`)
- [x] 1-second windows (`notebooks/02_build_windows.ipynb`), including a test of how the papers' split might have been built
- [x] Feature extraction (`notebooks/03_features.ipynb`)
- [ ] Baseline classifier and CNN-LSTM reproduction
- [ ] Leave-one-subject-out and leave-one-crew-out evaluation
- [ ] Event-label experiments and calibration analysis

No model has been trained yet, so there are no accuracy results in this repo.

## Data
Kaggle competition "Reducing Commercial Aviation Fatalities" (`train.csv`, 4,867,421 rows, 18 pilots
in 9 crews, 20 EEG channels). The data is not in this repo. Download it with the Kaggle CLI after
accepting the competition rules, and place `train.csv` in a folder linked as `data/`.
The NASA release lists no license; the Kaggle competition rules should be checked before any redistribution.

## Environment
HPRC Launch cluster, JupyterLab on a CPU node, Python 3.12 in a personal virtualenv.
Packages: pandas, numpy, scipy, scikit-learn, matplotlib, ipykernel.

## Reproducing the results so far
Run the notebooks in order from the `notebooks/` folder (kernel "Python (pilot)"):

    01_data_audit.ipynb    -> reads ../data/train.csv
    02_build_windows.ipynb -> writes ../data/windows_X.npy and windows_meta.csv
    03_features.ipynb      -> writes ../data/features.npy

## Known differences from the papers
- The papers state 22 EEG channels; the data file has 20.
- Table 2 of Nguyen et al. (2025) gives a total of 18,888 segments, but its rows sum to 19,008.
  Our windowing gives 18,976.
- The papers do not say how channels become a 1x20 model input; the features here average each
  feature across channels, which is an approximation.
- The papers describe a "chronological" split without saying how windows were ordered.
  Notebook 02 tests two possible readings.

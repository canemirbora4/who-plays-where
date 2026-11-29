# Who Plays Where?

Predicts a football player's position (11 classes) from EA Sports FC 25 attributes, plus the overall rating (OVR) as a side task.

## Data

Not included. Download it from [Kaggle](https://www.kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats) and put `male_players.csv` and `female_players.csv` in `data/raw/`.

## Run

```bash
conda env create -f environment.yml
conda activate who-plays-where
python notebooks/01_prepare_eda.py   # then 02 to 07 in order
```

Outputs go to `results/`. Set `RETRAIN=1` to retrain everything from scratch.

## Results

- Classification: 71.6% accuracy, macro-F1 0.594 (ensemble of 5 MLPs)
- Regression: R² 0.998 with one linear model per position

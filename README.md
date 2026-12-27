# Spotify hits: can audio features and genre predict a popular track?

**A4 project.** 89,740 unique Spotify tracks from 113 genres. My question was simple: **using only the track's audio features and its genre, how well can you tell if it will be a hit?** I picked `hit = popularity >= 70` on Spotify's 0-100 scale, tried five model families, and looked at what drives the predictions.

## Data

- **Source:** [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (public). 114,000 rows collected through the Spotify Web API.
- **Download:** `python src/00_download.py` pulls the zip through the Kaggle API without login.
- **Raw rows:** 114,000. I dropped 1 row with missing names and removed duplicate `track_id`s (a track can appear once per genre in this dataset), which left **89,740 unique tracks**. For a track in several genres, I kept the alphabetically first genre as its `track_genre`.
- **What I model:** a binary target, `hit` = 1 if Spotify popularity is 70 or higher, else 0. **3.5% of tracks are hits** (3,123 tracks).
- **Features (16, all from the track itself):** 15 numeric (`duration_min`, `explicit`, `is_collab`, `danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `time_signature`) plus `track_genre` (113 categories).
- **Leakage guard:** `popularity` is the target source and is not a feature. Track id, track name, album name and artist names are also excluded, so the model cannot learn "BTS = hit" from the name. `is_collab` only says if the artist string has more than one artist.
- **Split:** stratified random 80/20. The dataset has no release dates, so a time split is not possible. Train = 71,792 tracks (hit rate 3.49%); test = 17,948 tracks (hit rate 3.48%).

## Results at a glance

Test set: 17,948 tracks, hit rate 3.48%. 95% ranges are bootstrap confidence intervals.

| Model | CV log loss | Test ROC-AUC | Test PR-AUC | Test Brier | Test log loss |
|---|---:|---:|---:|---:|---:|
| Base rate (one number for every track) | - | 0.500 | 0.0348 | 0.0336 | 0.1511 |
| Decision Tree | 0.1541 | 0.6836 | 0.1565 | 0.0315 | 0.1644 |
| Extra Trees | 0.1158 | 0.8831 | 0.2507 | 0.0294 | 0.1154 |
| Random Forest | 0.1147 | 0.8873 | **0.2777** | **0.0290** | 0.1136 |
| Logistic Regression | 0.1096 | **0.8940** | 0.2280 | 0.0295 | 0.1098 |
| **Hist Gradient Boosting (selected)** | **0.1088** | 0.8938 [0.8848, 0.9021] | 0.2519 | 0.0291 | **0.1095** |

- I tuned five models with stratified 3-fold CV on the training part. Hist Gradient Boosting won on **lowest CV log loss (0.1088)**, so it is the saved model.
- The top four models are close on ROC-AUC (0.883-0.894). Logistic Regression is almost tied with the winner, which tells me the signal is mostly simple and additive.
- Calibration is very good: slope 1.03, mean prediction 0.0345 vs actual 0.0348.

## Main findings

- **Genre is the big one.** `track_genre` has permutation importance 0.063, about 10× the next feature, and SHAP 2.06 vs 0.36 for `instrumentalness`. Genres differ a lot: in the test set indie hits 31.3%, latino 27.5%, dance 26.9% and k-pop 24.4%; 34 of 113 genres have **zero** hits in the whole dataset (tango, trance, techno, trip-hop, black-metal, bluegrass and others).
- **Hits sound louder and less instrumental.** On test, hits have loudness -6.8 vs -8.5 dB, danceability 0.62 vs 0.56, acousticness 0.23 vs 0.33, instrumentalness 0.04 vs 0.18, valence 0.50 vs 0.47, and are a bit shorter (3.58 vs 3.84 min). `instrumentalness` and `acousticness` are the top numeric features after genre in both permutation importance and SHAP.
- **Explicit tracks are over 2× as likely to hit.** 7.3% hit rate for explicit tracks vs 3.1% for clean ones.
- **Sweet spot length is 3-4 minutes.** Hit rate is 4.8% for 3-4 min tracks, against 3.3% for 2-3 min, 0.9% for 2 min or less, and 1.7% for over 5 min.
- **The model ranks well.** The top predicted decile has an actual hit rate of 19.8% (5.7× the base), and the bottom three deciles have no hits at all.
- **Threshold tip:** at 0.15 the model flags 1,108 tracks (6.2% of test) with 25.4% precision and 45.0% recall. At 0.20 it flags 724 tracks (4.0%) at 30.0% precision. At 0.50 it flags 38 tracks at 47.4% precision.
- **Biggest predicted hits were right.** ANTIFRAGILE by LE SSERAFIM (0.608), Butter by BTS (0.607), SUPER BOARD by Stray Kids (0.585) and Kiss Me More by Doja Cat;SZA (0.570) all hit.
- **Biggest misses show the data limits.** Tumbando El Club (latino) scored 0.598 but has popularity 40. Ed Sheeran's "Visiting Hours" scored 0.578 but has popularity 0 in this snapshot. BTS's "21st Century Girl" scored 0.580 with popularity 65, just under the line. Some well-known tracks simply have low or zero popularity in this dataset.
- **Artists that beat the model (test set, small samples):** Adele 7 hits vs 1.33 expected, XXXTENTACION 6 vs 0.99, Bad Bunny 6 vs 1.59, The Neighbourhood 7 vs 2.74, ABBA 4 vs 0.44. Treat these as fun facts, not proof.

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/00_download.py     # downloads the Spotify tracks zip from Kaggle
python run_all.py             # prepare -> EDA -> models -> interpretation
```

Tested with Python 3.12 on Windows. The full pipeline took about 7 minutes. Step 3 (model tuning) took 6.1 minutes and step 4 took 20 seconds.

## Project structure

```
a4-spotify-hits/
  run_all.py                 one entry point for steps 0-4
  requirements.txt
  src/
    00_download.py           download and extract dataset.csv
    common.py                paths, features, split, plot style
    01_prepare.py            clean tracks, build target, validate
    02_eda.py                EDA, 8 figures, eda_stats.json
    03_models.py             five tuned models, baseline, calibration,
                             thresholds
    04_interpret.py          permutation, SHAP, PDP, genres, artists,
                             biggest hits and misses
  reports/
    validation.json, eda_stats.json, model_comparison.csv, model_results.json,
    threshold_analysis.csv, lift_deciles.csv, genre_performance.csv,
    artist_performance.csv, biggest_hits.csv, biggest_misses.csv,
    permutation_importance.csv, shap_mean_abs.csv, interpretation.json
    figures/fig01 ... fig21
  models/hit_model.joblib     selected pipeline (preprocessing + Hist Gradient Boosting)
  data/                      raw and cleaned data (ignored by git)
```

## Model card

- **Target:** track has Spotify popularity 70+ (1) or not (0). **Unit:** one track.
- **Features (16):** 15 numeric audio/metadata features plus genre.
- **Leakage guard:** no popularity, no names, no artist identity. Audio features and genre are what Spotify shows before a track plays anywhere.
- **Selected model:** Hist Gradient Boosting (learning rate 0.05, 200 iterations, 31 leaves) inside a median-impute + one-hot pipeline.
- **Use it for:** ranking which tracks look most likely to hit, and understanding which genres and audio traits go with popularity. **Not for:** predicting a specific song's streams, artist scouting, or causal claims ("make it loud and it will hit").

## Limits

- Signal is mostly **genre**, not sound. Change the genre mix and the results change. The dataset's genre label came from the Kaggle collector, not from a single Spotify field.
- No release date, so no time split. A new track competes against older tracks in a random split. The dataset has no recency information.
- Popularity in this snapshot is noisy. Some famous tracks show 0 (Ed Sheeran's "Visiting Hours", "See You Again" by Wiz Khalifa), which creates false misses.
- A track that appears in several genres is counted once under its alphabetically first genre. That can shift some genre counts.
- Artist fame is not a feature by design. A model that knows the artist would score higher, but that would be a name lookup, not a song property.
- No causal claims: the model shows which features go with high popularity, not what makes a song popular.

## Credit

Data: Spotify Tracks Dataset by `maharshipandya` on Kaggle. All code and figures in this repo were made for this project.

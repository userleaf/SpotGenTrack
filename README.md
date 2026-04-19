# Multimodal Analysis of Audio and Lyrical Features for Song Popularity Prediction

This repository contains the replication package for a Data Informatics course project. The objective of this research is to investigate the predictive power of multimodal data—specifically, combining Spotify's acoustic features with Genius lyric data—to forecast the commercial success (popularity) of music tracks.

## Dataset
This project utilizes the **SpotGenTrack Popularity Dataset**. 
* **Note:** To keep the repository lightweight, the raw data files are not included in this repository. 
* To run the code locally, you must place the `spotify_tracks.csv` file inside a directory named `Data Sources/` at the root level of this project.

## Repository Structure
* `interim_report.pdf` / `.tex`: The IEEE-formatted interim report detailing the research questions, literature review, data profiling, and baseline metrics.
* `baseline_analysis.py`: The Python script responsible for data cleaning, outlier removal, and calculating the naive baseline performance.
* `.gitignore`: Configured to exclude the `Data Sources/` and `Features Extracted/` directories from version control.

## Phase 1: Data Profiling & Naive Baseline
The initial phase of this project established a clean dataset and a statistical performance floor.

### Outlier Filtering
An initial inspection revealed severe textual outliers, including complete audiobook transcripts (e.g., Rudyard Kipling short stories). The `baseline_analysis.py` script applies a dual-criteria filter to isolate actual music tracks:
1.  **Speechiness Constraint:** Tracks with a Spotify `speechiness` value $\ge 0.66$ (indicating purely spoken word).
2.  **Lexical Constraint:** Tracks with a total word count $> 800$ words.
Applying this filter removed 1,111 extreme outliers, resulting in a clean dataset of 100,828 rows.

### Baseline Metrics
A naive baseline was formulated relying on the simplest statistical assumption: predicting the exact mean popularity score of the training dataset for every instance. 
* **Target Mean Popularity:** 40.11
* **Mean Absolute Error (MAE):** 13.32
* **Root Mean Squared Error (RMSE):** 16.56

## Next Steps (Phase 2)
Future development will address the machine learning research question (RQ2) by implementing an ensemble regression model (e.g., Random Forest Regressor). This model will be trained on concatenated continuous audio descriptors and vectorized lyric representations (TF-IDF/Word2Vec) to attempt to achieve an MAE significantly lower than the 13.32 baseline.

## How to Run
Ensure you have `pandas`, `numpy`, and `scikit-learn` installed in your Python environment.
```bash
# Clone the repository
git clone [https://github.com/yourusername/your-repo-name.git](https://github.com/yourusername/your-repo-name.git)
cd your-repo-name

# Run the baseline analysis (ensure Data Sources/spotify_tracks.csv exists)
python baseline_analysis.py

# Cued — Music Genre Classification for a Streaming App

B.Tech CSE 2023–27, Semester VII  
Foundations of AI, ML & Data Science and Machine Learning & Model Building

Cued classifies songs into ten genres using the pre-extracted features in GTZAN's
`Data/features_30_sec.csv`. Each row describes one audio clip using measurements
such as MFCCs, tempo, and spectral centroid. Any substitute dataset requires instructor approval.

## Exam Deliverables

| Open the file | Where to look |
|---|---|
| [PCA Notebook](deliverables/01_PCA_Genre_Map.ipynb) | **Scaled Features** and **2-D Genre Map** |
| [Model Notebook](deliverables/02_Model_Comparison.ipynb) | **Held-Out Macro Metrics for the Three Models** and **Per-Genre Precision and Recall** |
| [Tuning Log](deliverables/03_Tuning_Log.md) | **RandomizedSearchCV Search Space** and **Best Parameters** |
| [SHAP Report](deliverables/04_SHAP_Report.pdf) | **Rock vs Metal** and **Classical vs Jazz** |
| [Product Brief](deliverables/05_Product_Brief.md) | **How the tag appears on the track page** |

Open the notebooks in Jupyter from the project root or the `deliverables` folder. The tables and plots are saved in the notebooks. To rerun the analysis, install the packages in `requirements.txt` and run the notebook cells.

# Hospital Appointment No-Show Prediction

Predicting whether a patient will miss a scheduled medical appointment, using ~110,000 public health records from Vitoria, Brazil. The aim is a model a clinic could actually use: flag the patients most likely to not turn up so reminders or overbooking can be targeted at them.

## The problem

About 80% of patients attend their appointments, so the target is imbalanced. That single fact shapes the whole project. A model that blindly predicts "attends" scores ~80% accuracy while being completely useless, so the real work is in feature engineering, controlling leakage, handling the imbalance, and evaluating on the metrics that survive imbalance (precision, recall, ROC-AUC) rather than accuracy.

## Dataset

[Medical Appointment No-Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (Kaggle). Download `KaggleV2-May-2016.csv` and place it in the project root.

Two quirks worth knowing:
- The `No-show` column reads `"Yes"` when the patient did **not** attend. The notebook maps this to a clear binary where `1 = missed`.
- A few column names are misspelt in the source (`Hipertension`, `Handcap`). The notebook reads the file as-is and renames them, so no manual editing is needed.

## How to run

```bash
# 1. Set up an environment (optional but recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add KaggleV2-May-2016.csv to the project root

# 4. Launch the notebook
jupyter notebook no_show_prediction.ipynb
```

Run the cells top to bottom. `shap` and `imbalanced-learn` power the last two sections; if they are not installed, those cells degrade gracefully instead of erroring.

## Approach

| Step | What it does |
|------|--------------|
| Cleaning | Parses the date columns, drops a single negative-age record, collapses the 0-4 `Handicap` field to a binary flag. |
| Target | Maps `No-show == "Yes"` to `1 = missed`. |
| Feature engineering | Lead time (appointment date minus booking date), same-day flag, calendar features, gender, and a frequency-encoded neighbourhood. Every feature is knowable at booking time, so no leakage. |
| Imbalance | Class weights via XGBoost's `scale_pos_weight`, compared against SMOTE. |
| Model | XGBoost classifier. |
| Evaluation | ROC-AUC, PR-AUC, confusion matrix, and a threshold sweep that frames the cutoff as a business decision. |
| Interpretation | Feature importance and SHAP values. |

## Key findings

- **Lead time is the strongest predictor.** The longer the gap between booking and appointment, the more likely a no-show.
- **SMS reminders and same-day bookings** also move the needle.
- **Class weights matched SMOTE** on ROC-AUC, so the simpler approach was kept.
- ROC-AUC lands around **0.72 to 0.74**, which is the realistic ceiling on this dataset.

## A deliberate choice

Age is kept raw rather than binned into groups. Tree models split on it directly, so bucketing would only throw information away. Knowing why not to bin matters more than binning by habit.

## Next steps

- Cross-validation instead of a single train/test split.
- Light hyperparameter tuning.
- Probability calibration if the scores are going to drive real reminder decisions.

## Project structure

```
.
├── no_show_prediction.ipynb    # the analysis
├── requirements.txt
├── README.md
└── KaggleV2-May-2016.csv       # download separately from Kaggle
```

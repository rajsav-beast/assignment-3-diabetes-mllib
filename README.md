# Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib

**Student name:** Rajsav  
**Roll number:** DL.AI.U4AID24129

## Project files

- `data/pima_diabetes.csv` — public Pima Indians diabetes dataset, 768 rows, under 10 MB.
- `src/diabetes_pipeline.py` — PySpark MLlib program.
- `requirements.txt` — Python dependency for a local PySpark setup.

## Dataset and source

This project uses the Pima Indians diabetes dataset. A public CSV copy is available at [the raw dataset URL](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv). The copy used here has column headers added for easier reading. The file is small enough for the dataset upload limit.

The columns `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` contain zero values that are treated as unrecorded measurements. Those zeros are converted to null and filled with median values learned from the training split. Zero pregnancies is a valid value and is kept. Other invalid records are reported and excluded.

## Run the program

Install Java, Python 3, and Spark/PySpark 3.5.x. Then, from this folder, run:

```bash
spark-submit src/diabetes_pipeline.py
```

The script prints dataset checks, the training and testing row counts, a comparison table for the three models, the best model by positive-class F1-score, and predictions for two fictional example records.

## Pipeline and evaluation

The input features are `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, and `Age`. The target is `Outcome` (`0` or `1`). A fixed 80/20 train/test split is used. Median imputation, `VectorAssembler`, and `StandardScaler` are fitted as part of each Spark MLlib pipeline; the three classifiers are Logistic Regression, Decision Tree, and Random Forest.

Accuracy is measured across both classes. Precision, recall, and F1-score are calculated for the positive class (`Outcome = 1`) so the comparison focuses on detecting positive cases. The script ranks models by positive-class F1-score and prints the selected model. Values can vary with the Spark version and split behavior, so use the table printed by your run as the result table in the submission.

## Brief interpretation and limits

The metrics describe performance on one held-out portion of this small dataset. They are not evidence that the model is suitable for healthcare use. The Pima dataset has limited population coverage, and a predicted class is not a medical diagnosis. The two new records in the script are fictional examples added only to show how the pipeline makes predictions.

## About distributed processing

Spark represents input records as partitions and schedules tasks to process those partitions across available executors. The MLlib estimators build models from the training data, and Spark coordinates the distributed data operations used during preprocessing, fitting, and scoring. A local Spark run demonstrates the same pipeline without multiple worker machines.

## Submission checklist

- Upload this project as a separate Assignment 3 source-code ZIP.
- Upload `data/pima_diabetes.csv` separately to Google Drive and paste its share link in the dataset upload field.
- Use the raw dataset URL above for the original dataset link field.
- If the form requires a GitHub URL, upload the project files to a public repository and paste that URL. The Drive ZIP link belongs in the separate source ZIP field.

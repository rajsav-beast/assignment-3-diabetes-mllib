from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.sql import SparkSession, functions as F


FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
IMPUTED_COLUMNS = [f"{column}_imputed" for column in ZERO_MEANS_MISSING]
ASSEMBLER_COLUMNS = [
    "Pregnancies",
    *IMPUTED_COLUMNS,
    "DiabetesPedigreeFunction",
    "Age",
]


def main():
    project_dir = Path(__file__).resolve().parents[1]
    dataset_path = project_dir / "data" / "pima_diabetes.csv"

    spark = (
        SparkSession.builder
        .appName("Diabetes Prediction with Spark MLlib")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        data = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(str(dataset_path))
        )

        print("=== Dataset structure ===")
        data.printSchema()
        print(f"Rows: {data.count()}")
        data.show(5, truncate=False)

        print("\n=== Missing values before cleaning ===")
        data.select([
            F.count(F.when(F.col(column).isNull(), 1)).alias(column)
            for column in data.columns
        ]).show(truncate=False)

        print("\n=== Zero values treated as missing in clinical measurements ===")
        data.agg(*[
            F.sum(F.when(F.col(column) == 0, 1).otherwise(0)).alias(column)
            for column in ZERO_MEANS_MISSING
        ]).show(truncate=False)

        invalid_condition = (
            (F.col("Pregnancies") < 0)
            | (F.col("Glucose") < 0)
            | (F.col("BloodPressure") < 0)
            | (F.col("SkinThickness") < 0)
            | (F.col("Insulin") < 0)
            | (F.col("BMI") < 0)
            | (F.col("Age") <= 0)
            | (F.col("DiabetesPedigreeFunction") < 0)
            | (~F.col("Outcome").isin(0, 1))
        )
        invalid_rows = data.filter(invalid_condition)
        print("\n=== Invalid rows ===")
        print(f"Invalid row count: {invalid_rows.count()}")
        invalid_rows.show(truncate=False)

        cleaned = data.filter(~invalid_condition)
        for column in FEATURE_COLUMNS:
            cleaned = cleaned.withColumn(column, F.col(column).cast("double"))
        cleaned = cleaned.withColumn("Outcome", F.col("Outcome").cast("double"))

        # In this dataset, zero is used for several unrecorded clinical measurements.
        # Keep valid zero pregnancies, and impute the five measurements below with
        # medians learned only from the training split.
        for column in ZERO_MEANS_MISSING:
            cleaned = cleaned.withColumn(
                column,
                F.when(
                    F.col(column).isNull() | (F.col(column) == 0),
                    F.lit(None).cast("double"),
                ).otherwise(F.col(column)),
            )

        training_data, test_data = cleaned.randomSplit([0.8, 0.2], seed=42)
        print(f"\nTraining rows: {training_data.count()}")
        print(f"Testing rows: {test_data.count()}")

        imputer = Imputer(
            inputCols=ZERO_MEANS_MISSING,
            outputCols=IMPUTED_COLUMNS,
            strategy="median",
        )
        assembler = VectorAssembler(
            inputCols=ASSEMBLER_COLUMNS,
            outputCol="unscaledFeatures",
            handleInvalid="error",
        )
        scaler = StandardScaler(
            inputCol="unscaledFeatures",
            outputCol="features",
            withStd=True,
            withMean=True,
        )

        classifiers = {
            "Logistic Regression": LogisticRegression(
                featuresCol="features", labelCol="Outcome", maxIter=100
            ),
            "Decision Tree": DecisionTreeClassifier(
                featuresCol="features", labelCol="Outcome", maxDepth=5, seed=42
            ),
            "Random Forest": RandomForestClassifier(
                featuresCol="features", labelCol="Outcome", numTrees=100,
                maxDepth=6, seed=42
            ),
        }

        evaluators = {
            "Accuracy": MulticlassClassificationEvaluator(
                labelCol="Outcome", metricName="accuracy"
            ),
            "Precision": MulticlassClassificationEvaluator(
                labelCol="Outcome", metricName="precisionByLabel", metricLabel=1.0
            ),
            "Recall": MulticlassClassificationEvaluator(
                labelCol="Outcome", metricName="recallByLabel", metricLabel=1.0
            ),
            "F1-score": MulticlassClassificationEvaluator(
                labelCol="Outcome", metricName="fMeasureByLabel", metricLabel=1.0
            ),
        }

        fitted_models = {}
        result_rows = []
        for name, classifier in classifiers.items():
            pipeline = Pipeline(stages=[imputer, assembler, scaler, classifier])
            model = pipeline.fit(training_data)
            predictions = model.transform(test_data)
            metrics = {
                metric_name: evaluator.evaluate(predictions)
                for metric_name, evaluator in evaluators.items()
            }
            fitted_models[name] = model
            result_rows.append((name, metrics["Accuracy"], metrics["Precision"],
                                metrics["Recall"], metrics["F1-score"]))

        results = spark.createDataFrame(
            result_rows,
            ["Model", "Accuracy", "Precision (class 1)",
             "Recall (class 1)", "F1-score (class 1)"],
        )
        print("\n=== Test-set model comparison ===")
        results.orderBy(F.desc("F1-score (class 1)")).show(truncate=False)

        best_name = max(result_rows, key=lambda row: row[4])[0]
        best_model = fitted_models[best_name]
        print(f"Best model by class 1 F1-score: {best_name}")

        # Fictional examples for demonstrating how the trained pipeline predicts.
        new_patient_rows = [
            (2, 120.0, 70.0, 25.0, 100.0, 30.5, 0.45, 28),
            (6, 165.0, 82.0, 35.0, 200.0, 38.2, 0.78, 52),
        ]
        new_patients = spark.createDataFrame(new_patient_rows, FEATURE_COLUMNS)
        for column in ZERO_MEANS_MISSING:
            new_patients = new_patients.withColumn(
                column,
                F.when(
                    F.col(column).isNull() | (F.col(column) == 0),
                    F.lit(None).cast("double"),
                ).otherwise(F.col(column).cast("double")),
            )
        predictions = best_model.transform(new_patients)
        print("\n=== Predictions for fictional example records ===")
        predictions.select(
            *FEATURE_COLUMNS,
            F.col("prediction").cast("int").alias("Predicted Outcome"),
        ).show(truncate=False)
        print("Predicted Outcome 1 means the model assigned the positive class; it is not a diagnosis.")

        print("\n=== Pipeline query plan ===")
        best_model.transform(test_data).select("features", "prediction").explain("formatted")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

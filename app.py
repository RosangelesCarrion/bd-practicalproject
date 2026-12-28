"""
Big Data - Spark Practical Work
Tests the saved model (best_model) on unseen flight data.

Usage:
    spark-submit app.py <path to the test data> [--model <path>] [--output <folder>]

The path can be a CSV file (also .bz2 or .gz), a folder with several of them or a pattern.
"""
import argparse
import sys
from functools import reduce
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ---------------------------------------------------------------------------
# 1. Loading and format validation (same code as in the notebook)
# ---------------------------------------------------------------------------
CATEGORICAL = ["UniqueCarrier", "Origin", "Dest"]
NUMERIC = ["Year", "Month", "DayofMonth", "DayOfWeek", "CRSDepTime", "CRSElapsedTime",
           "ArrDelay", "DepDelay", "Distance", "TaxiOut"]
COLUMNS = NUMERIC + CATEGORICAL
REQUIRED = ["DepDelay"]   # without DepDelay a flight cannot be predicted

# Other names used by the US DoT for the same variable
ALIASES = {"reportingairline": "UniqueCarrier", "opuniquecarrier": "UniqueCarrier"}

# What a valid value looks like. Anything else is counted as "invalid".
VALID = {
    "Year": "Year BETWEEN 1987 AND 2100",
    "Month": "Month BETWEEN 1 AND 12",
    "DayofMonth": "DayofMonth BETWEEN 1 AND 31",
    "DayOfWeek": "DayOfWeek BETWEEN 1 AND 7",
    "CRSDepTime": "CRSDepTime BETWEEN 0 AND 2400 AND CRSDepTime % 100 < 60",
    "CRSElapsedTime": "CRSElapsedTime > 0",
    "ArrDelay": "ArrDelay BETWEEN -1440 AND 5000",
    "DepDelay": "DepDelay BETWEEN -1440 AND 5000",
    "Distance": "Distance > 0",
    "TaxiOut": "TaxiOut >= 0",
    "UniqueCarrier": "UniqueCarrier RLIKE '[A-Za-z]'",
    "Origin": "Origin RLIKE '^[A-Za-z0-9]{3}$' AND Origin RLIKE '[A-Za-z]'",
    "Dest": "Dest RLIKE '^[A-Za-z0-9]{3}$' AND Dest RLIKE '[A-Za-z]'",
}


def list_csv_files(spark, path):
    """Data files (plain or compressed CSV) in a file, folder or pattern: (non-empty, empty)."""
    hadoop = spark._jvm.org.apache.hadoop.fs
    pattern = hadoop.Path(path)
    fs = pattern.getFileSystem(spark._jsc.hadoopConfiguration())
    matches = fs.globStatus(pattern)
    if not matches:
        raise ValueError(f"The path '{path}' does not exist")
    files, empty = [], []
    for match in matches:
        found = fs.listFiles(match.getPath(), True)   # True: also inside subfolders
        while found.hasNext():
            status = found.next()
            name = status.getPath().getName().lower()
            is_data = name.endswith((".csv", ".csv.bz2", ".csv.gz", ".txt")) or "." not in name
            if is_data and not name.startswith(("_", ".")):   # "_SUCCESS", ".crc"...
                (files if status.getLen() > 0 else empty).append(status.getPath().toString())
    return sorted(files), sorted(empty)


def read_file(spark, file):
    """Read one file as text and give its columns the standard names."""
    raw = spark.read.option("header", "true").csv(file)

    # "DEP_DELAY", "depdelay" and "DepDelay" are the same variable
    standard = {c.lower(): c for c in COLUMNS} | ALIASES
    found = {}
    for position, name in enumerate(raw.columns):
        key = name.strip().lower().replace("_", "").replace(" ", "")
        if key in standard:
            found.setdefault(standard[key], position)

    raw = raw.toDF(*[f"c{i}" for i in range(len(raw.columns))])
    selected = []
    for c in COLUMNS:
        if c in found:
            text = F.trim(F.col(f"c{found[c]}"))
            value = F.when(~F.upper(text).isin("", "NA", "NULL"), text)
        else:
            value = F.lit(None).cast("string")
        selected.append(value.alias(f"{c}_raw"))
    missing = [c for c in COLUMNS if c not in found]
    return raw.select(F.lit(file.split("/")[-1]).alias("file"), *selected), missing


def load_flights(spark, path):
    """Load all the files, whatever their column order, and unify their types."""
    files, empty = list_csv_files(spark, path)
    warnings = [f"{f.split('/')[-1]}: the file is empty, skipped" for f in empty]
    if not files:
        reason = "all the files are empty" if empty else "no CSV files found"
        raise ValueError(f"No data in '{path}': {reason}")

    parts = []
    for file in files:
        part, missing = read_file(spark, file)
        name = file.split("/")[-1]
        blocking = [c for c in REQUIRED if c in missing]
        if blocking:
            raise ValueError(f"{name}: required columns not found: {blocking}")
        if missing:
            warnings.append(f"{name}: columns not found, treated as missing: {missing}")
        parts.append(part)
    df = reduce(lambda a, b: a.unionByName(b), parts)

    # try_cast returns null for a malformed value instead of stopping the job
    for c in NUMERIC:
        text = f"replace({c}_raw, ':', '')" if c == "CRSDepTime" else f"{c}_raw"
        df = df.withColumn(c, F.expr(f"try_cast({text} AS DOUBLE)"))
    for c in CATEGORICAL:
        df = df.withColumn(c, F.col(f"{c}_raw"))

    # A value that is present but not valid becomes null and is marked as invalid
    for c in COLUMNS:
        ok = F.coalesce(F.expr(VALID[c]), F.lit(False))
        df = (df.withColumn(f"{c}_bad", F.col(f"{c}_raw").isNotNull() & ~ok)
                .withColumn(c, F.when(ok, F.col(c))))
    return df.drop(*[f"{c}_raw" for c in COLUMNS]), warnings


def format_report(df):
    """Per file: rows, % of missing values and % of invalid values of each column."""
    pct = lambda cond: F.round(100 * F.avg(cond.cast("double")), 2)
    return (df.groupBy("file").agg(
        F.count("*").alias("rows"),
        *[pct(F.col(c).isNull() & ~F.col(f"{c}_bad")).alias(f"{c}_missing") for c in COLUMNS],
        *[pct(F.col(f"{c}_bad")).alias(f"{c}_invalid") for c in COLUMNS])
        .orderBy("file").collect())


def print_format_report(report):
    for r in report:
        print(f"\n{r['file']}: {r['rows']:,} rows")
        if r["rows"] == 0:
            print("  only a header, no flights")
            continue
        print(f"  {'column':<16}{'% missing':>10}{'% invalid':>11}")
        for c in COLUMNS:
            missing, invalid = r[f"{c}_missing"], r[f"{c}_invalid"]
            flag = "  <-- check the format" if invalid > 1 else (
                   "  <-- no data" if missing == 100 else "")
            print(f"  {c:<16}{missing:>10}{invalid:>11}{flag}")


# ---------------------------------------------------------------------------
# 2. Evaluation
# ---------------------------------------------------------------------------
def metrics(df, prediction):
    """RMSE, MAE and R2 of a prediction column."""
    return {m: RegressionEvaluator(labelCol="label", predictionCol=prediction,
                                   metricName=m).evaluate(df)
            for m in ("rmse", "mae", "r2")}


def show_sample(predictions):
    print("\n=== Sample of predictions ===")
    (predictions.select("UniqueCarrier", "Origin", "Dest", "DepDelay",
                        F.col("label").alias("ArrDelay"),
                        F.round("prediction", 1).alias("prediction"))
     .show(10, truncate=False))


def evaluate(evaluated):
    print("=== Global performance (minutes) ===")
    print(f"{'':<28}{'RMSE':>9}{'MAE':>9}{'R2':>9}")
    for name, column in [("best_model", "prediction"),
                         ("Baseline (= DepDelay)", "DepDelay")]:
        m = metrics(evaluated, column)
        print(f"{name:<28}{m['rmse']:>9.3f}{m['mae']:>9.3f}{m['r2']:>9.3f}")

    error = F.col("prediction") - F.col("label")
    summary = [F.count("*").alias("flights"),
               F.round(F.sqrt(F.avg(error * error)), 2).alias("RMSE"),
               F.round(F.avg(F.abs(error)), 2).alias("MAE"),
               F.round(F.avg(error), 2).alias("mean_error"),
               F.round(100 * F.avg((F.abs(error) <= 15).cast("double")), 1)
                .alias("pct_within_15_min")]

    print("\n=== Performance by real arrival delay ===")
    group = (F.when(F.col("label") <= 0, "1. on time or early")
             .when(F.col("label") <= 15, "2. 1-15 min")
             .when(F.col("label") <= 60, "3. 16-60 min")
             .when(F.col("label") <= 180, "4. 61-180 min")
             .otherwise("5. more than 180 min"))
    evaluated.groupBy(group.alias("delay")).agg(*summary).orderBy("delay").show(truncate=False)

    print("=== Performance by year ===")
    evaluated.groupBy(F.col("Year").cast("int").alias("Year")).agg(*summary).orderBy("Year").show()


# ---------------------------------------------------------------------------
# 3. Main program
# ---------------------------------------------------------------------------
def run(spark, data_path, model_path, output_path=None):
    print(f"\n=== Loading test data: {data_path} ===")
    flights, warnings = load_flights(spark, data_path)
    for w in warnings:
        print(f"WARNING: {w}")

    print("\n=== Format validation ===")
    report = format_report(flights)
    print_format_report(report)
    total = sum(r["rows"] for r in report)
    if total == 0:
        raise ValueError("The files only have a header, there are no flights")

    print(f"\n=== Loading model: {model_path} ===")
    model = PipelineModel.load(model_path)

    # The pipeline predicts every flight that took off (with DepDelay).
    # ArrDelay is not needed to predict, only to evaluate.
    predictions = (model.transform(flights)
                   .select("Year", "Month", "DayofMonth", "UniqueCarrier", "Origin", "Dest",
                           "CRSDepTime", "DepDelay", "label", "prediction")
                   .cache())
    predicted = predictions.count()
    evaluated = predictions.where(F.col("label").isNotNull()).cache()
    n_evaluated = evaluated.count()
    print(f"Flights read: {total:,} | predicted: {predicted:,} | "
          f"evaluated (with ArrDelay): {n_evaluated:,} | "
          f"not predicted (no DepDelay, e.g. cancelled): {total - predicted:,}")
    if predicted == 0:
        raise ValueError("There are no flights with DepDelay to predict")

    show_sample(predictions)
    if output_path:
        (predictions.withColumnRenamed("label", "ArrDelay")
         .write.mode("overwrite").option("header", "true").csv(output_path))
        print(f"Predictions saved in: {output_path}\n")

    if n_evaluated == 0:
        print("WARNING: the test data has no ArrDelay values, so the model cannot be evaluated")
        return
    evaluate(evaluated)


def main():
    parser = argparse.ArgumentParser(description="Test best_model on unseen flight data")
    parser.add_argument("data_path", help="CSV file, folder or pattern with the test data")
    parser.add_argument("--model", default=(Path(__file__).resolve().parent / "best_model").as_posix(),
                        help="path to the model (default: best_model, next to app.py)")
    parser.add_argument("--output", help="optional folder to save the predictions as CSV")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("FlightDelayTest").getOrCreate()
    spark.sparkContext.setLogLevel("OFF")
    try:
        run(spark, args.data_path, args.model, args.output)
    except Exception as e:
        # Short message instead of a long Java trace
        print(f"\nERROR: {str(e).splitlines()[0]}", file=sys.stderr)
        sys.exit(1)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

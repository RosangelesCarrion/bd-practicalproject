"""
Compares how the data was stored in each year, before training or testing.
It joins all the files in one general table and shows one row per file.

Usage:
    spark-submit check_years.py <folder with the files of all the years>
"""
import sys

from pyspark.sql import SparkSession

from app import COLUMNS, format_report, list_csv_files, load_flights


def compare_headers(spark, path):
    """Files whose columns are not the same as those of the first file."""
    files, _ = list_csv_files(spark, path)
    headers = {f.split("/")[-1]: spark.read.option("header", "true").csv(f).columns
               for f in files}
    print(f"\n=== Columns of the {len(files)} files ===")
    first = next(iter(headers), None)
    for name, columns in headers.items():
        reference = headers[first]
        if columns == reference:
            status = "same as the first file"
        elif sorted(columns) == sorted(reference):
            status = "DIFFERENT ORDER"
        else:
            status = (f"DIFFERENT NAMES | new: {sorted(set(columns) - set(reference))} "
                      f"| absent: {sorted(set(reference) - set(columns))}")
        print(f"{name:<22}{len(columns):>4} columns  {status}")


def print_table(report, kind):
    """One row per file and one column per variable."""
    print(f"\n=== % of {kind} values ===")
    print(f"{'file':<22}{'rows':>12}" + "".join(f"{c[:9]:>10}" for c in COLUMNS))
    for r in report:
        print(f"{r['file']:<22}{r['rows']:>12,}"
              + "".join(f"{r[f'{c}_{kind}']:>10}" for c in COLUMNS))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    spark = SparkSession.builder.appName("CheckYears").getOrCreate()
    spark.sparkContext.setLogLevel("OFF")
    try:
        compare_headers(spark, sys.argv[1])
        flights, warnings = load_flights(spark, sys.argv[1])
        for w in warnings:
            print("WARNING:", w)
        report = format_report(flights)
        print_table(report, "missing")
        print_table(report, "invalid")
        print(f"\nTotal: {len(report)} files, {sum(r['rows'] for r in report):,} flights")
    except Exception as e:
        print(f"\nERROR: {str(e).splitlines()[0]}", file=sys.stderr)
        sys.exit(1)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

# bd-practicalproject

Big Data (UPM) - Spark Practical Work: predicting the arrival delay of commercial flights.

Members: Paula Rodriguez, Rosangeles Carrión, Alejandra Chirinos

- `notebook.ipynb`: exploration, processing, training and validation. Reads the data from `../training_data/`.
- `app.py`: tests `best_model` on new data: `spark-submit app.py <path to the test data>`.
- `best_model/`: the trained pipeline, saved by the notebook.
- `check_years.py`: auxiliary script to compare the format of the files of all the years (not part of the delivery).
- `make_zip.py`: builds the ZIP for Moodle with only the files that must be delivered.

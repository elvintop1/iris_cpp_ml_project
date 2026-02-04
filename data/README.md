# Iris dataset file

Put the dataset file here as:

```
data/iris.csv
```

This project supports both:
- **UCI** `iris.data` (no header)
- **Kaggle** `Iris.csv` (often has a header and an `Id` column)

## Option A (recommended): UCI file

Download the raw file and save it as `data/iris.csv`.

### With curl
```bash
curl -L "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data" -o iris.csv
```

### With wget
```bash
wget "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data" -O iris.csv
```

## Option B: Kaggle file

If your Kaggle file is named `Iris.csv`, just move/rename it to:

```
data/iris.csv
```

The loader will automatically skip the header row and handle the extra `Id` column.

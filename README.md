# Iris ML in C++ (from scratch)

This is a small **C++17** project that implements a reusable mini-ML pipeline and several classic models **from scratch**.

Included models:

**Classification**
- **Softmax Regression** (multiclass logistic regression trained by gradient descent)
- **Gaussian Naive Bayes (GNB)**
- **Linear Discriminant Analysis (LDA)**
- **Quadratic Discriminant Analysis (QDA)**
- **Linear SVM** (one-vs-rest, hinge loss)
- **RBF Kernel SVM** (one-vs-rest, SMO)
- **k-Nearest Neighbors (kNN)**
- **Decision Tree (CART, Gini impurity)**
- **Random Forest** (bagged trees)
- **Gradient Boosted Trees (GBT)** (one-vs-rest logistic boosting)
- **ANN / MLP** (1 hidden layer, ReLU, softmax)

**Unsupervised**
- **PCA** (Principal Component Analysis)
- **k-means** clustering

**Regression**
- **Linear Regression** (batch gradient descent)

The project uses the **Iris** dataset (4 numeric features, 3 classes, 150 samples).

## Project layout

```
iris_cpp_ml_project/
  CMakeLists.txt
  include/
    dataset.hpp
    regression_dataset.hpp
    split.hpp
    scaler.hpp
    metrics.hpp
    models/
      softmax_regression.hpp
      gaussian_nb.hpp
      lda.hpp
      qda.hpp
      linear_svm.hpp
      rbf_svm.hpp
      knn.hpp
      decision_tree.hpp
      random_forest.hpp
      gradient_boosted_trees.hpp
      mlp.hpp
      linear_regression.hpp
      pca.hpp
      kmeans.hpp
    utils/
      str.hpp
      parse.hpp
      linalg.hpp
  src/
    main.cpp
    dataset.cpp
    split.cpp
    scaler.cpp
    metrics.cpp
    models/
      softmax_regression.cpp
      gaussian_nb.cpp
      lda.cpp
      qda.cpp
      linear_svm.cpp
      rbf_svm.cpp
      knn.cpp
      decision_tree.cpp
      random_forest.cpp
      gradient_boosted_trees.cpp
      mlp.cpp
      linear_regression.cpp
      pca.cpp
      kmeans.cpp
  data/
    iris.csv
    README.md
```

## 1) Dataset

A copy of `iris.csv` is included in `data/iris.csv`.

You can replace it with:
- UCI `iris.data` (no header)
- Kaggle `Iris.csv` (header + optional `Id` column)

The loader auto-detects and handles both.

## 2) Build

### Linux / macOS
```bash
cmake -S . -B build
cmake --build build -j
```

### Windows (Visual Studio)
```powershell
cmake -S . -B build
cmake --build build --config Release
```

Executable:
- Linux/macOS: `build/iris_ml`
- Windows: `build/Release/iris_ml.exe`

## 3) Run

### Softmax Regression (default)
```bash
./build/iris_ml --data data/iris.csv --model softmax
```

### Gaussian Naive Bayes
```bash
./build/iris_ml --data data/iris.csv --model nb --no_scale
```

### LDA / QDA
```bash
./build/iris_ml --data data/iris.csv --model lda --no_scale
./build/iris_ml --data data/iris.csv --model qda --no_scale
```

### Linear SVM
```bash
./build/iris_ml --data data/iris.csv --model svm --lr 0.01 --svm_lambda 0.001
```

### RBF Kernel SVM
```bash
./build/iris_ml --data data/iris.csv --model svm_rbf --svm_C 1.0 --rbf_gamma 0.5
```

### kNN
```bash
./build/iris_ml --data data/iris.csv --model knn --k 7
```

### Decision Tree
```bash
./build/iris_ml --data data/iris.csv --model tree --max_depth 5
```

### Random Forest
```bash
./build/iris_ml --data data/iris.csv --model forest --n_estimators 100
```

### Gradient Boosted Trees (GBT)
```bash
./build/iris_ml --data data/iris.csv --model gbt --gb_n_estimators 200 --gb_lr 0.1 --gb_max_depth 3
```

### ANN / MLP
```bash
./build/iris_ml --data data/iris.csv --model ann --hidden 16 --lr 0.05 --epochs 2000
```

### Linear Regression (predict an Iris feature)
This turns Iris into a small regression problem:
- choose a target feature (0..3) and predict it from the other 3.

```bash
./build/iris_ml --data data/iris.csv --model linreg --reg_target petal_width
```

### Disable scaling
```bash
./build/iris_ml --data data/iris.csv --no_scale
```

### Unsupervised: PCA / k-means
```bash
./build/iris_ml --data data/iris.csv --model pca --pca_components 2
./build/iris_ml --data data/iris.csv --model kmeans --kmeans_k 3
```

### Optional preprocessing: PCA before a classifier
```bash
./build/iris_ml --data data/iris.csv --model svm_rbf --pca_components 2
```

For the full CLI help:
```bash
./build/iris_ml --help
```

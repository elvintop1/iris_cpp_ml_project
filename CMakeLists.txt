cmake_minimum_required(VERSION 3.16)

project(iris_ml_cpp
  VERSION 0.4.0
  DESCRIPTION "Minimal ML-from-scratch C++ project using the Iris dataset"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Warnings (adjust if needed)
if (MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_executable(iris_ml
  src/main.cpp
  src/dataset.cpp
  src/split.cpp
  src/scaler.cpp
  src/metrics.cpp

  src/models/softmax_regression.cpp
  src/models/gaussian_nb.cpp
  src/models/lda.cpp
  src/models/qda.cpp
  src/models/linear_svm.cpp
  src/models/rbf_svm.cpp

  src/models/knn.cpp

  src/models/decision_tree.cpp
  src/models/random_forest.cpp
  src/models/gradient_boosted_trees.cpp

  src/models/mlp.cpp

  src/models/linear_regression.cpp

  src/models/pca.cpp
  src/models/kmeans.cpp
)

target_include_directories(iris_ml PRIVATE include)

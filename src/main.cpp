#include "dataset.hpp"
#include "metrics.hpp"
#include "scaler.hpp"
#include "split.hpp"

#include "models/decision_tree.hpp"
#include "models/gradient_boosted_trees.hpp"
#include "models/gaussian_nb.hpp"
#include "models/kmeans.hpp"
#include "models/knn.hpp"
#include "models/lda.hpp"
#include "models/pca.hpp"
#include "models/rbf_svm.hpp"
#include "models/linear_svm.hpp"
#include "models/linear_regression.hpp"
#include "models/mlp.hpp"
#include "models/qda.hpp"
#include "models/random_forest.hpp"
#include "models/softmax_regression.hpp"

#include "utils/str.hpp"

#include <cmath>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

static void print_help() {
  std::cout <<
R"(iris_ml - Minimal ML-from-scratch project in C++ (Iris dataset)

USAGE:
  iris_ml [--data PATH] [--model softmax|knn|tree|forest|gbt|ann|linreg|nb|lda|qda|svm|svm_rbf|kmeans|pca]
         [--test_ratio R] [--seed N] [--no_scale]
         [model options]

COMMON OPTIONS:
  --data PATH           Path to iris CSV file (default: data/iris.csv)
  --model NAME          softmax, nb, lda, qda, svm, svm_rbf, knn, tree, forest, gbt, ann, linreg, kmeans, pca (default: softmax)
  --test_ratio R        Fraction for test split (default: 0.2)
  --seed N              Random seed for splitting/shuffling (default: 42)
  --no_scale            Disable standardization (default: scaling enabled)
  -h, --help            Show help

OPTIONAL PREPROCESSING:
  --pca_components N    Apply PCA to reduce features to N components (0=disabled) (default: 0)
  --pca_iters N         Power-iteration steps per component for PCA (default: 500)

CLASSIFICATION MODELS:
  softmax  - Multiclass logistic regression (gradient descent)
  nb       - Gaussian Naive Bayes
  lda      - Linear Discriminant Analysis
  qda      - Quadratic Discriminant Analysis
  svm      - Linear SVM (one-vs-rest, hinge loss, SGD)
  svm_rbf  - RBF-kernel SVM (one-vs-rest, SMO)
  knn      - k-Nearest Neighbors
  tree     - Decision Tree (CART, Gini)
  forest   - Random Forest (bagged trees)
  gbt      - Gradient Boosted Trees (one-vs-rest logistic)
  ann      - Small neural net (1 hidden layer, ReLU, softmax)

UNSUPERVISED MODELS:
  pca      - Principal Component Analysis (prints explained variance + first rows)
  kmeans   - k-means clustering (prints inertia + clustering -> label accuracy)

REGRESSION MODEL:
  linreg   - Linear Regression (batch gradient descent)
            Uses Iris features and predicts one feature from the other 3.

GENERAL TRAINING OPTIONS (used by some models):
  --lr X                Learning rate (softmax, ann, linreg, svm)
  --l2 X                L2 regularization (softmax, ann, linreg) or lambda (svm)
  --epochs N            Training epochs (softmax, ann, linreg, svm)
  --verbose_every N     Print loss every N epochs (softmax, ann, linreg, svm; 0 = silent)

NAIVE BAYES OPTIONS:
  --var_smoothing X     Variance smoothing added to each feature variance (default: 1e-9)

LDA/QDA OPTIONS:
  --cov_reg X           Diagonal regularization added to covariance matrices (default: 1e-6)

SVM OPTIONS:
  --svm_lambda X        L2 regularization strength (overrides --l2) (default: 1e-3)

RBF SVM OPTIONS:
  --svm_C X             Box constraint C (default: 1.0)
  --rbf_gamma X         RBF kernel gamma (default: 0.5)
  --smo_passes N        SMO max passes without changes (default: 10)
  --smo_tol X           SMO KKT tolerance (default: 1e-3)

KNN OPTIONS:
  --k N                 Number of neighbors (default: 5)

TREE OPTIONS:
  --max_depth N         Max depth (<=0 = unlimited) (default: 5)
  --min_samples_split N Minimum samples to split (default: 2)
  --min_samples_leaf N  Minimum samples per leaf (default: 1)
  --max_features N      Features to consider per split (0=all) (default: 0)

FOREST OPTIONS:
  --n_estimators N      Number of trees (default: 50)
  --max_depth N         Max depth per tree (default: 5)
  --min_samples_split N Minimum samples to split (default: 2)
  --min_samples_leaf N  Minimum samples per leaf (default: 1)
  --max_features N      Features per split (0=sqrt(d)) (default: 0)
  --no_bootstrap        Disable bootstrap sampling (default: bootstrap enabled)

GBT OPTIONS:
  --gb_n_estimators N   Number of boosting rounds (default: 100)
  --gb_lr X             Learning rate (default: 0.1)
  --gb_max_depth N      Max depth of each regression tree (default: 3)
  --gb_subsample X      Fraction of samples per tree (default: 1.0)

ANN OPTIONS:
  --hidden N            Hidden layer size (default: 16)

KMEANS OPTIONS:
  --kmeans_k N          Number of clusters (default: 3)
  --kmeans_iters N      Max Lloyd iterations (default: 200)
  --kmeans_n_init N     Number of restarts (default: 10)
  --no_kmeans_pp        Disable k-means++ init (default: enabled)

LINREG OPTIONS:
  --reg_target T        Which Iris feature to predict:
                          0=sepal_length, 1=sepal_width,
                          2=petal_length, 3=petal_width
                        You can also pass names like "petal_width".
                        (default: 2)

EXAMPLES:
  ./iris_ml --data data/iris.csv --model softmax
  ./iris_ml --data data/iris.csv --model nb --no_scale
  ./iris_ml --data data/iris.csv --model lda --no_scale
  ./iris_ml --data data/iris.csv --model qda --no_scale
  ./iris_ml --data data/iris.csv --model svm --lr 0.01 --svm_lambda 0.001
  ./iris_ml --data data/iris.csv --model svm_rbf --svm_C 1.0 --rbf_gamma 0.5
  ./iris_ml --data data/iris.csv --model knn --k 7
  ./iris_ml --data data/iris.csv --model tree --max_depth 5
  ./iris_ml --data data/iris.csv --model forest --n_estimators 100
  ./iris_ml --data data/iris.csv --model gbt --gb_n_estimators 200 --gb_lr 0.1
  ./iris_ml --data data/iris.csv --model ann --hidden 16 --lr 0.05
  ./iris_ml --data data/iris.csv --model linreg --reg_target petal_width
  ./iris_ml --data data/iris.csv --model pca --pca_components 2
  ./iris_ml --data data/iris.csv --model kmeans --kmeans_k 3
)";
}

static bool has_flag(const std::vector<std::string>& args, const std::string& flag) {
  for (const auto& a : args) if (a == flag) return true;
  return false;
}

static std::string get_arg_value(const std::vector<std::string>& args, const std::string& key,
                                 const std::string& def) {
  for (size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] == key) return args[i + 1];
  }
  return def;
}

static int get_arg_int(const std::vector<std::string>& args, const std::string& key, int def) {
  std::string s = get_arg_value(args, key, "");
  if (s.empty()) return def;
  return std::stoi(s);
}

static double get_arg_double(const std::vector<std::string>& args, const std::string& key, double def) {
  std::string s = get_arg_value(args, key, "");
  if (s.empty()) return def;
  return std::stod(s);
}

static void print_confusion(const std::vector<std::vector<int>>& cm) {
  int K = static_cast<int>(cm.size());
  std::cout << "\nConfusion matrix (rows=true, cols=pred):\n";
  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < K; ++j) {
      std::cout << std::setw(4) << cm[i][j];
    }
    std::cout << "\n";
  }
}

static int parse_reg_target(const std::string& s) {
  std::string t = utils::to_lower(utils::trim(s));
  if (t.empty()) return 2;

  bool is_int = !t.empty() && (std::isdigit(static_cast<unsigned char>(t[0])) || t[0] == '-' || t[0] == '+');
  if (is_int) {
    try {
      int v = std::stoi(t);
      return v;
    } catch (...) {
    }
  }

  static const std::unordered_map<std::string, int> map = {
      {"sepal_length", 0}, {"sepal_len", 0}, {"sepal_length_cm", 0},
      {"sepal_width", 1},  {"sepal_wid", 1}, {"sepal_width_cm", 1},
      {"petal_length", 2}, {"petal_len", 2}, {"petal_length_cm", 2},
      {"petal_width", 3},  {"petal_wid", 3}, {"petal_width_cm", 3},
  };

  auto it = map.find(t);
  if (it != map.end()) return it->second;

  throw std::runtime_error("Invalid --reg_target '" + s + "'. Use 0..3 or a name like petal_width.");
}

static RegressionDataset iris_feature_regression_dataset(const Dataset& ds, int target_col) {
  if (ds.n_features != 4) {
    throw std::runtime_error("iris_feature_regression_dataset: expected 4 features (Iris)");
  }
  if (target_col < 0 || target_col >= ds.n_features) {
    throw std::runtime_error("iris_feature_regression_dataset: target_col out of range");
  }

  RegressionDataset out;
  out.n_features = ds.n_features - 1;
  out.X.reserve(ds.size());
  out.y.reserve(ds.size());

  for (const auto& row : ds.X) {
    if (static_cast<int>(row.size()) != ds.n_features) {
      throw std::runtime_error("iris_feature_regression_dataset: row feature size mismatch");
    }

    out.y.push_back(row[static_cast<size_t>(target_col)]);

    std::vector<double> x;
    x.reserve(static_cast<size_t>(out.n_features));
    for (int j = 0; j < ds.n_features; ++j) {
      if (j == target_col) continue;
      x.push_back(row[static_cast<size_t>(j)]);
    }
    out.X.push_back(std::move(x));
  }

  return out;
}

int main(int argc, char** argv) {
  try {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

    if (has_flag(args, "-h") || has_flag(args, "--help")) {
      print_help();
      return 0;
    }

    const std::string data_path = get_arg_value(args, "--data", "data/iris.csv");
    const std::string model = get_arg_value(args, "--model", "softmax");
    const double test_ratio = get_arg_double(args, "--test_ratio", 0.2);
    const int seed = get_arg_int(args, "--seed", 42);
    const bool do_scale = !has_flag(args, "--no_scale");

    const int pca_components = get_arg_int(args, "--pca_components", 0);
    const int pca_iters = get_arg_int(args, "--pca_iters", 500);

    Dataset ds = load_iris_csv(data_path);
    std::cout << "Loaded dataset: " << ds.size() << " samples, "
              << ds.n_features << " features, "
              << ds.n_classes << " classes\n";


    if (model == "pca") {
      Dataset work = ds;

      if (do_scale) {
        StandardScaler scaler;
        scaler.fit(work);
        work = scaler.transform(work);
        std::cout << "Scaling: enabled (StandardScaler)\n";
      } else {
        std::cout << "Scaling: disabled\n";
      }

      PCA::Params pp;
      pp.n_components = (pca_components > 0) ? pca_components : 2;
      pp.n_iter = pca_iters;
      pp.seed = static_cast<uint32_t>(seed + 97);

      PCA pca(pp);
      pca.fit(work);
      Dataset Z = pca.transform(work);

      std::cout << "\nPCA fitted: components=" << pp.n_components << "\n";
      const auto& ratio = pca.explained_variance_ratio();
      double sum = 0.0;
      for (size_t i = 0; i < ratio.size(); ++i) {
        sum += ratio[i];
        std::cout << "  PC" << (i + 1) << " explained variance ratio: "
                  << std::fixed << std::setprecision(6) << ratio[i] << "\n";
      }
      std::cout << "  Total explained variance (shown PCs): "
                << std::fixed << std::setprecision(6) << sum << "\n";

      std::cout << "\nFirst 10 projected samples (z = PCA(x)):\n";
      const size_t show = std::min<size_t>(10, Z.size());
      for (size_t i = 0; i < show; ++i) {
        std::cout << "  i=" << i << " y=" << ds.y[i] << " z=[";
        for (int j = 0; j < Z.n_features; ++j) {
          std::cout << std::fixed << std::setprecision(6) << Z.X[i][static_cast<size_t>(j)];
          if (j + 1 < Z.n_features) std::cout << ", ";
        }
        std::cout << "]\n";
      }

      return 0;
    }


    if (model == "linreg" || model == "linear_regression") {
      const int target = parse_reg_target(get_arg_value(args, "--reg_target", "2"));
      RegressionDataset rds = iris_feature_regression_dataset(ds, target);

      RegressionDatasetSplit sp = train_test_split(rds, test_ratio, static_cast<uint32_t>(seed));
      std::cout << "Split: train=" << sp.train.size() << ", test=" << sp.test.size() << "\n";

      RegressionDataset train = sp.train;
      RegressionDataset test = sp.test;

      if (do_scale) {
        StandardScaler scaler;
        scaler.fit(train);
        train = scaler.transform(train);
        test = scaler.transform(test);
        std::cout << "Scaling: enabled (StandardScaler)\n";
      } else {
        std::cout << "Scaling: disabled\n";
      }

      LinearRegression::Params p;
      p.learning_rate = get_arg_double(args, "--lr", 0.05);
      p.l2 = get_arg_double(args, "--l2", 0.0);
      p.epochs = get_arg_int(args, "--epochs", 2000);
      p.verbose_every = get_arg_int(args, "--verbose_every", 200);

      LinearRegression reg(p);
      reg.fit(train);
      std::vector<double> y_pred = reg.predict(test);

      double mse = mean_squared_error(test.y, y_pred);
      double mae = mean_absolute_error(test.y, y_pred);
      double r2 = r2_score(test.y, y_pred);

      std::cout << "\nRegression metrics (predicting Iris feature " << target << "):\n";
      std::cout << "  MSE: " << std::fixed << std::setprecision(6) << mse << "\n";
      std::cout << "  MAE: " << std::fixed << std::setprecision(6) << mae << "\n";
      std::cout << "  R^2: " << std::fixed << std::setprecision(6) << r2 << "\n";
      return 0;
    }

    DatasetSplit sp = train_test_split(ds, test_ratio, static_cast<uint32_t>(seed));
    std::cout << "Split: train=" << sp.train.size() << ", test=" << sp.test.size() << "\n";

    Dataset train = sp.train;
    Dataset test = sp.test;

    if (do_scale) {
      StandardScaler scaler;
      scaler.fit(train);
      train = scaler.transform(train);
      test = scaler.transform(test);
      std::cout << "Scaling: enabled (StandardScaler)\n";
    } else {
      std::cout << "Scaling: disabled\n";
    }

    if (pca_components > 0) {
      PCA::Params pp;
      pp.n_components = pca_components;
      pp.n_iter = pca_iters;
      pp.seed = static_cast<uint32_t>(seed + 97);

      PCA pca(pp);
      pca.fit(train);
      train = pca.transform(train);
      test = pca.transform(test);

      const auto& ratio = pca.explained_variance_ratio();
      double sum = 0.0;
      for (double r : ratio) sum += r;
      std::cout << "PCA: enabled (components=" << pp.n_components
                << ", explained_var=" << std::fixed << std::setprecision(4) << sum << ")\n";
    }

    std::vector<int> y_pred;

    if (model == "softmax") {
      SoftmaxRegression::Params p;
      p.learning_rate = get_arg_double(args, "--lr", 0.1);
      p.l2 = get_arg_double(args, "--l2", 0.001);
      p.epochs = get_arg_int(args, "--epochs", 2000);
      p.verbose_every = get_arg_int(args, "--verbose_every", 200);
      p.seed = static_cast<uint32_t>(seed + 123);

      SoftmaxRegression clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "nb" || model == "gnb" || model == "gaussian_nb" || model == "naive_bayes") {
      GaussianNBClassifier::Params p;
      p.var_smoothing = get_arg_double(args, "--var_smoothing", 1e-9);

      GaussianNBClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "lda") {
      LDAClassifier::Params p;
      p.cov_reg = get_arg_double(args, "--cov_reg", 1e-6);

      LDAClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "qda") {
      QDAClassifier::Params p;
      p.cov_reg = get_arg_double(args, "--cov_reg", 1e-6);

      QDAClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "svm" || model == "linear_svm") {
      LinearSVMClassifier::Params p;
      p.learning_rate = get_arg_double(args, "--lr", 0.01);

      const double svm_lambda = get_arg_double(args, "--svm_lambda", std::numeric_limits<double>::quiet_NaN());
      if (std::isnan(svm_lambda)) {
        p.lambda = get_arg_double(args, "--l2", 1e-3);
      } else {
        p.lambda = svm_lambda;
      }

      p.epochs = get_arg_int(args, "--epochs", 2000);
      p.verbose_every = get_arg_int(args, "--verbose_every", 200);
      p.seed = static_cast<uint32_t>(seed + 23);

      LinearSVMClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "svm_rbf" || model == "rbf_svm") {
      RBFSVMClassifier::Params p;
      p.C = get_arg_double(args, "--svm_C", 1.0);
      p.gamma = get_arg_double(args, "--rbf_gamma", 0.5);
      p.max_passes = get_arg_int(args, "--smo_passes", 10);
      p.tol = get_arg_double(args, "--smo_tol", 1e-3);
      p.seed = static_cast<uint32_t>(seed + 29);

      RBFSVMClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "kmeans") {
      KMeans::Params p;
      p.k = get_arg_int(args, "--kmeans_k", 3);
      p.max_iters = get_arg_int(args, "--kmeans_iters", 200);
      p.n_init = get_arg_int(args, "--kmeans_n_init", 10);
      p.kmeans_pp = !has_flag(args, "--no_kmeans_pp");
      p.seed = static_cast<uint32_t>(seed + 41);

      KMeans km(p);
      km.fit(train.X);

      const std::vector<int> c_train = km.predict(train.X);
      const std::vector<int> c_test = km.predict(test.X);

      std::vector<std::vector<int>> counts(static_cast<size_t>(p.k), std::vector<int>(static_cast<size_t>(ds.n_classes), 0));
      std::vector<int> cluster_size(static_cast<size_t>(p.k), 0);

      for (size_t i = 0; i < c_train.size(); ++i) {
        const int c = c_train[i];
        const int lbl = train.y[i];
        if (0 <= c && c < p.k && 0 <= lbl && lbl < ds.n_classes) {
          counts[static_cast<size_t>(c)][static_cast<size_t>(lbl)] += 1;
          cluster_size[static_cast<size_t>(c)] += 1;
        }
      }

      std::vector<int> cluster_to_label(static_cast<size_t>(p.k), 0);
      for (int c = 0; c < p.k; ++c) {
        int best_lbl = 0;
        int best_cnt = counts[static_cast<size_t>(c)][0];
        for (int lbl = 1; lbl < ds.n_classes; ++lbl) {
          const int cnt = counts[static_cast<size_t>(c)][static_cast<size_t>(lbl)];
          if (cnt > best_cnt) {
            best_cnt = cnt;
            best_lbl = lbl;
          }
        }
        cluster_to_label[static_cast<size_t>(c)] = best_lbl;
      }

      std::cout << "KMeans: k=" << p.k
                << ", inertia(train)=" << std::fixed << std::setprecision(6) << km.inertia() << "\n";
      std::cout << "Cluster -> label mapping (train majority):\n";
      for (int c = 0; c < p.k; ++c) {
        std::cout << "  cluster " << c
                  << " (n=" << cluster_size[static_cast<size_t>(c)] << ") -> label "
                  << cluster_to_label[static_cast<size_t>(c)] << "\n";
      }

      y_pred.reserve(test.size());
      for (size_t i = 0; i < c_test.size(); ++i) {
        const int c = c_test[i];
        int lbl = 0;
        if (0 <= c && c < p.k) {
          lbl = cluster_to_label[static_cast<size_t>(c)];
        }
        y_pred.push_back(lbl);
      }

    } else if (model == "knn") {
      int k = get_arg_int(args, "--k", 5);
      KNNClassifier clf(k);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "tree" || model == "decision_tree") {
      DecisionTreeClassifier::Params p;
      p.max_depth = get_arg_int(args, "--max_depth", 5);
      p.min_samples_split = get_arg_int(args, "--min_samples_split", 2);
      p.min_samples_leaf = get_arg_int(args, "--min_samples_leaf", 1);
      p.max_features = get_arg_int(args, "--max_features", 0);
      p.seed = static_cast<uint32_t>(seed + 7);

      DecisionTreeClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "forest" || model == "random_forest" || model == "rf") {
      RandomForestClassifier::Params p;
      p.n_estimators = get_arg_int(args, "--n_estimators", 50);
      p.max_depth = get_arg_int(args, "--max_depth", 5);
      p.min_samples_split = get_arg_int(args, "--min_samples_split", 2);
      p.min_samples_leaf = get_arg_int(args, "--min_samples_leaf", 1);
      p.max_features = get_arg_int(args, "--max_features", 0);
      p.bootstrap = !has_flag(args, "--no_bootstrap");
      p.seed = static_cast<uint32_t>(seed + 11);

      RandomForestClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "gbt" || model == "gboost" || model == "gradient_boosting") {
      GradientBoostedTreesClassifier::Params p;
      p.n_estimators = get_arg_int(args, "--gb_n_estimators", 100);
      p.learning_rate = get_arg_double(args, "--gb_lr", 0.1);
      p.max_depth = get_arg_int(args, "--gb_max_depth", 3);
      p.subsample = get_arg_double(args, "--gb_subsample", 1.0);
      p.min_samples_split = get_arg_int(args, "--min_samples_split", 2);
      p.min_samples_leaf = get_arg_int(args, "--min_samples_leaf", 1);
      p.verbose_every = get_arg_int(args, "--verbose_every", 0);
      p.seed = static_cast<uint32_t>(seed + 31);

      GradientBoostedTreesClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else if (model == "ann" || model == "mlp") {
      MLPClassifier::Params p;
      p.hidden_size = get_arg_int(args, "--hidden", 16);
      p.learning_rate = get_arg_double(args, "--lr", 0.05);
      p.l2 = get_arg_double(args, "--l2", 1e-4);
      p.epochs = get_arg_int(args, "--epochs", 2000);
      p.verbose_every = get_arg_int(args, "--verbose_every", 200);
      p.seed = static_cast<uint32_t>(seed + 17);

      MLPClassifier clf(p);
      clf.fit(train);
      y_pred = clf.predict(test);

    } else {
      throw std::runtime_error("Unknown --model '" + model + "'. Use --help.");
    }

    double acc = accuracy(test.y, y_pred);
    std::cout << "\nTest accuracy: " << std::fixed << std::setprecision(4) << acc << "\n";
    auto cm = confusion_matrix(test.y, y_pred, ds.n_classes);
    print_confusion(cm);

    return 0;

  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n\n";
    print_help();
    return 1;
  }
}

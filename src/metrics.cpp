#include "metrics.hpp"

#include <cmath>
#include <stdexcept>

double accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
  if (y_true.size() != y_pred.size()) {
    throw std::runtime_error("accuracy: size mismatch");
  }
  if (y_true.empty()) return 0.0;

  size_t correct = 0;
  for (size_t i = 0; i < y_true.size(); ++i) {
    if (y_true[i] == y_pred[i]) ++correct;
  }
  return static_cast<double>(correct) / static_cast<double>(y_true.size());
}

std::vector<std::vector<int>> confusion_matrix(const std::vector<int>& y_true,
                                               const std::vector<int>& y_pred,
                                               int K) {
  if (y_true.size() != y_pred.size()) {
    throw std::runtime_error("confusion_matrix: size mismatch");
  }
  if (K <= 0) throw std::runtime_error("confusion_matrix: K must be > 0");

  std::vector<std::vector<int>> cm(K, std::vector<int>(K, 0));
  for (size_t i = 0; i < y_true.size(); ++i) {
    int t = y_true[i];
    int p = y_pred[i];
    if (0 <= t && t < K && 0 <= p && p < K) {
      cm[t][p] += 1;
    }
  }
  return cm;
}


double mean_squared_error(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
  if (y_true.size() != y_pred.size()) {
    throw std::runtime_error("mean_squared_error: size mismatch");
  }
  if (y_true.empty()) return 0.0;

  double s = 0.0;
  for (size_t i = 0; i < y_true.size(); ++i) {
    double e = y_pred[i] - y_true[i];
    s += e * e;
  }
  return s / static_cast<double>(y_true.size());
}

double mean_absolute_error(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
  if (y_true.size() != y_pred.size()) {
    throw std::runtime_error("mean_absolute_error: size mismatch");
  }
  if (y_true.empty()) return 0.0;

  double s = 0.0;
  for (size_t i = 0; i < y_true.size(); ++i) {
    s += std::fabs(y_pred[i] - y_true[i]);
  }
  return s / static_cast<double>(y_true.size());
}

double r2_score(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
  if (y_true.size() != y_pred.size()) {
    throw std::runtime_error("r2_score: size mismatch");
  }
  if (y_true.empty()) return 0.0;

  double mean = 0.0;
  for (double v : y_true) mean += v;
  mean /= static_cast<double>(y_true.size());

  double sse = 0.0;
  double sst = 0.0;
  for (size_t i = 0; i < y_true.size(); ++i) {
    double err = y_pred[i] - y_true[i];
    sse += err * err;
    double diff = y_true[i] - mean;
    sst += diff * diff;
  }

  if (sst <= 1e-12) return 0.0;
  return 1.0 - (sse / sst);
}

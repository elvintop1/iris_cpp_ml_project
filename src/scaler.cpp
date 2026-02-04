#include "scaler.hpp"

#include <cmath>
#include <stdexcept>

void StandardScaler::fit(const std::vector<std::vector<double>>& X) {
  if (X.empty()) throw std::runtime_error("StandardScaler::fit: empty matrix");

  const int d = static_cast<int>(X[0].size());
  if (d <= 0) throw std::runtime_error("StandardScaler::fit: invalid feature count");

  const size_t n = X.size();
  mean_.assign(d, 0.0);
  stdev_.assign(d, 0.0);

  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d) {
      throw std::runtime_error("StandardScaler::fit: inconsistent row feature count");
    }
    for (int j = 0; j < d; ++j) mean_[j] += row[j];
  }
  for (int j = 0; j < d; ++j) mean_[j] /= static_cast<double>(n);

  for (const auto& row : X) {
    for (int j = 0; j < d; ++j) {
      double diff = row[j] - mean_[j];
      stdev_[j] += diff * diff;
    }
  }

  for (int j = 0; j < d; ++j) {
    double var = stdev_[j] / static_cast<double>(n);
    stdev_[j] = std::sqrt(var);
    if (stdev_[j] < 1e-12) stdev_[j] = 1.0;
  }

  fitted_ = true;
}

std::vector<std::vector<double>> StandardScaler::transform(const std::vector<std::vector<double>>& X) const {
  if (!fitted_) throw std::runtime_error("StandardScaler::transform: scaler not fitted");
  if (X.empty()) return {};

  const int d = static_cast<int>(mean_.size());
  if (d <= 0) throw std::runtime_error("StandardScaler::transform: invalid scaler state");

  std::vector<std::vector<double>> out = X;
  transform_in_place(out);
  return out;
}

void StandardScaler::transform_in_place(std::vector<std::vector<double>>& X) const {
  if (!fitted_) throw std::runtime_error("StandardScaler::transform_in_place: scaler not fitted");
  if (X.empty()) return;

  const int d = static_cast<int>(mean_.size());
  for (auto& row : X) {
    if (static_cast<int>(row.size()) != d) {
      throw std::runtime_error("StandardScaler::transform_in_place: feature count mismatch");
    }
    for (int j = 0; j < d; ++j) {
      row[j] = (row[j] - mean_[j]) / stdev_[j];
    }
  }
}

Dataset StandardScaler::transform(const Dataset& ds) const {
  if (!fitted_) throw std::runtime_error("StandardScaler::transform(Dataset): scaler not fitted");
  Dataset out = ds;
  out.X = transform(ds.X);
  return out;
}

RegressionDataset StandardScaler::transform(const RegressionDataset& ds) const {
  if (!fitted_) throw std::runtime_error("StandardScaler::transform(RegressionDataset): scaler not fitted");
  RegressionDataset out = ds;
  out.X = transform(ds.X);
  return out;
}

#include "split.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

static void check_ratio(double test_ratio) {
  if (test_ratio <= 0.0 || test_ratio >= 1.0) {
    throw std::runtime_error("train_test_split: test_ratio must be in (0,1)");
  }
}

DatasetSplit train_test_split(const Dataset& ds, double test_ratio, uint32_t seed) {
  check_ratio(test_ratio);
  if (ds.empty()) throw std::runtime_error("train_test_split: empty dataset");
  if (ds.X.size() != ds.y.size()) throw std::runtime_error("train_test_split: X/y size mismatch");

  const size_t n = ds.size();
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);

  std::mt19937 rng(seed);
  std::shuffle(idx.begin(), idx.end(), rng);

  const size_t n_test = static_cast<size_t>(std::llround(static_cast<double>(n) * test_ratio));
  const size_t n_train = n - n_test;
  if (n_train == 0 || n_test == 0) {
    throw std::runtime_error("train_test_split: split produced empty train or test");
  }

  DatasetSplit out;
  out.train.n_features = ds.n_features;
  out.train.n_classes = ds.n_classes;
  out.test.n_features = ds.n_features;
  out.test.n_classes = ds.n_classes;

  out.train.X.reserve(n_train);
  out.train.y.reserve(n_train);
  out.test.X.reserve(n_test);
  out.test.y.reserve(n_test);

  for (size_t i = 0; i < n_train; ++i) {
    size_t id = idx[i];
    out.train.X.push_back(ds.X[id]);
    out.train.y.push_back(ds.y[id]);
  }
  for (size_t i = 0; i < n_test; ++i) {
    size_t id = idx[n_train + i];
    out.test.X.push_back(ds.X[id]);
    out.test.y.push_back(ds.y[id]);
  }

  return out;
}

RegressionDatasetSplit train_test_split(const RegressionDataset& ds, double test_ratio, uint32_t seed) {
  check_ratio(test_ratio);
  if (ds.empty()) throw std::runtime_error("train_test_split (regression): empty dataset");
  if (ds.X.size() != ds.y.size()) throw std::runtime_error("train_test_split (regression): X/y size mismatch");

  const size_t n = ds.size();
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);

  std::mt19937 rng(seed);
  std::shuffle(idx.begin(), idx.end(), rng);

  const size_t n_test = static_cast<size_t>(std::llround(static_cast<double>(n) * test_ratio));
  const size_t n_train = n - n_test;
  if (n_train == 0 || n_test == 0) {
    throw std::runtime_error("train_test_split (regression): split produced empty train or test");
  }

  RegressionDatasetSplit out;
  out.train.n_features = ds.n_features;
  out.test.n_features = ds.n_features;

  out.train.X.reserve(n_train);
  out.train.y.reserve(n_train);
  out.test.X.reserve(n_test);
  out.test.y.reserve(n_test);

  for (size_t i = 0; i < n_train; ++i) {
    size_t id = idx[i];
    out.train.X.push_back(ds.X[id]);
    out.train.y.push_back(ds.y[id]);
  }
  for (size_t i = 0; i < n_test; ++i) {
    size_t id = idx[n_train + i];
    out.test.X.push_back(ds.X[id]);
    out.test.y.push_back(ds.y[id]);
  }

  return out;
}

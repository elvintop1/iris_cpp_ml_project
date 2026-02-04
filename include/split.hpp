#pragma once
#include "dataset.hpp"
#include "regression_dataset.hpp"

#include <cstdint>

struct DatasetSplit {
  Dataset train;
  Dataset test;
};

struct RegressionDatasetSplit {
  RegressionDataset train;
  RegressionDataset test;
};

DatasetSplit train_test_split(const Dataset& ds, double test_ratio, uint32_t seed);

RegressionDatasetSplit train_test_split(const RegressionDataset& ds, double test_ratio, uint32_t seed);

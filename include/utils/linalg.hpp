#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>



namespace utils {

using Matrix = std::vector<std::vector<double>>;

inline Matrix make_matrix(int rows, int cols, double value = 0.0) {
  if (rows < 0 || cols < 0) {
    throw std::runtime_error("make_matrix: rows/cols must be non-negative");
  }
  return Matrix(static_cast<size_t>(rows), std::vector<double>(static_cast<size_t>(cols), value));
}

inline Matrix identity(int n) {
  if (n < 0) throw std::runtime_error("identity: n must be non-negative");
  Matrix I = make_matrix(n, n, 0.0);
  for (int i = 0; i < n; ++i) I[static_cast<size_t>(i)][static_cast<size_t>(i)] = 1.0;
  return I;
}

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("dot: size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

inline std::vector<double> mat_vec(const Matrix& A, const std::vector<double>& v) {
  if (A.empty()) return {};
  const size_t n = A.size();
  const size_t m = A[0].size();
  if (m != v.size()) throw std::runtime_error("mat_vec: dimension mismatch");

  std::vector<double> out(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    if (A[i].size() != m) throw std::runtime_error("mat_vec: ragged matrix");
    double s = 0.0;
    for (size_t j = 0; j < m; ++j) s += A[i][j] * v[j];
    out[i] = s;
  }
  return out;
}

inline double quad_form(const Matrix& A, const std::vector<double>& v) {
  std::vector<double> Av = mat_vec(A, v);
  return dot(v, Av);
}


inline bool invert_matrix(const Matrix& A, Matrix& inv, double& log_det, double eps = 1e-12) {
  const int n = static_cast<int>(A.size());
  if (n <= 0) return false;

  for (int i = 0; i < n; ++i) {
    if (static_cast<int>(A[static_cast<size_t>(i)].size()) != n) {
      throw std::runtime_error("invert_matrix: matrix must be square");
    }
  }

  Matrix M = A;
  inv = identity(n);

  double log_det_acc = 0.0;

  for (int col = 0; col < n; ++col) {
    int pivot_row = col;
    double best = std::abs(M[static_cast<size_t>(col)][static_cast<size_t>(col)]);
    for (int r = col + 1; r < n; ++r) {
      double v = std::abs(M[static_cast<size_t>(r)][static_cast<size_t>(col)]);
      if (v > best) {
        best = v;
        pivot_row = r;
      }
    }

    if (best < eps) {
      return false;
    }

    if (pivot_row != col) {
      std::swap(M[static_cast<size_t>(pivot_row)], M[static_cast<size_t>(col)]);
      std::swap(inv[static_cast<size_t>(pivot_row)], inv[static_cast<size_t>(col)]);
    }

    const double pivot = M[static_cast<size_t>(col)][static_cast<size_t>(col)];
    if (std::abs(pivot) < eps) return false;

    log_det_acc += std::log(std::abs(pivot));

    for (int j = 0; j < n; ++j) {
      M[static_cast<size_t>(col)][static_cast<size_t>(j)] /= pivot;
      inv[static_cast<size_t>(col)][static_cast<size_t>(j)] /= pivot;
    }

    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double factor = M[static_cast<size_t>(r)][static_cast<size_t>(col)];
      if (std::abs(factor) < eps) continue;
      for (int j = 0; j < n; ++j) {
        M[static_cast<size_t>(r)][static_cast<size_t>(j)] -= factor * M[static_cast<size_t>(col)][static_cast<size_t>(j)];
        inv[static_cast<size_t>(r)][static_cast<size_t>(j)] -= factor * inv[static_cast<size_t>(col)][static_cast<size_t>(j)];
      }
    }
  }

  log_det = log_det_acc;
  return true;
}

}

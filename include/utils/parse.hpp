#pragma once
#include <string>

namespace utils {

inline bool try_parse_double(const std::string& s, double& out) {
  try {
    size_t idx = 0;
    out = std::stod(s, &idx);
    return idx == s.size();
  } catch (...) {
    return false;
  }
}

inline bool try_parse_int(const std::string& s, int& out) {
  try {
    size_t idx = 0;
    out = std::stoi(s, &idx);
    return idx == s.size();
  } catch (...) {
    return false;
  }
}

}

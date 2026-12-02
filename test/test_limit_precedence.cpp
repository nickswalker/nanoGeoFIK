// SolverTuning::custom_limits applies only under LimitPreset::Custom. A
// non-null pointer used to override the Panda and FR3 presets too, so a
// tuning object reused across presets silently applied the wrong robot's
// limits.

#include <cmath>
#include <cstdlib>
#include <iostream>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;

int failures = 0;
void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}

bool same_rows(const Rows& a, unsigned na, const Rows& b, unsigned nb) {
  if (na != nb) return false;
  for (unsigned i = 0; i < na; ++i)
    for (int j = 0; j < 7; ++j)
      if (!(a[i][j] == b[i][j] || (std::isnan(a[i][j]) && std::isnan(b[i][j]))))
        return false;
  return true;
}

}  // namespace

int main() {
  // q7 = 3.0 is inside FR3's range (3.0159) but past Panda's (2.8973).
  const Q q = {0.2, -0.3, 0.1, -2.0, 0.4, 2.0, 3.0};
  const Eigen::Matrix4d T = franka_fk(q);
  const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
  const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2),
                                   T(1, 0), T(1, 1), T(1, 2),
                                   T(2, 0), T(2, 1), T(2, 2)};
  Rows rows;

  SolverTuning panda_with_pointer;
  panda_with_pointer.limit_preset = LimitPreset::Panda;
  panda_with_pointer.custom_limits = &kFr3JointLimits;
  unsigned n = franka_ik_q7(r, R, q[6], rows, panda_with_pointer);
  require(n > 0, "Panda preset: no rows");
  for (unsigned i = 0; i < n; ++i)
    require(std::isnan(rows[i][6]),
            "Panda preset with a custom pointer kept q7 = 3.0");

  SolverTuning custom;
  custom.limit_preset = LimitPreset::Custom;
  custom.custom_limits = &kFr3JointLimits;
  n = franka_ik_q7(r, R, q[6], rows, custom);
  bool kept = false;
  for (unsigned i = 0; i < n; ++i) kept = kept || rows[i][6] == 3.0;
  require(kept, "Custom preset with FR3 limits rejected q7 = 3.0");

  // The q5 solver's q7 window follows the preset in the same way.
  JointLimits tight = kPandaJointLimits;
  tight.lower[6] = 2.9;
  tight.upper[6] = 2.95;
  SolverTuning panda_tight_pointer;
  panda_tight_pointer.custom_limits = &tight;
  Rows with_pointer, without_pointer;
  const unsigned a = franka_ik_q5(r, R, q[4], with_pointer, panda_tight_pointer);
  const unsigned b = franka_ik_q5(r, R, q[4], without_pointer, SolverTuning{});
  require(same_rows(with_pointer, a, without_pointer, b),
          "Panda preset q5 changed with an unused custom pointer");

  if (failures) return EXIT_FAILURE;
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

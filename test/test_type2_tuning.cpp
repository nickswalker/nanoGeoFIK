// Regression test: at the type-2 singularity (axis 7 through the shoulder)
// the q4, q5 and q6 solvers, and their Jacobian variants, delegate to the q7
// solver with q7_sing.  They must hand over the caller's whole SolverTuning.
// franka_ik_q4, franka_J_ik_q4 and franka_J_ik_q5 used to pass
// SolverTuning{q1_sing}, which reset the limits to the Panda preset.
//
//   g++ -std=c++17 -O3 -march=native -I. -I/usr/include/eigen3 test/test_type2_tuning.cpp nanogeofik.cpp -o test_type2_tuning

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>

#include "nanogeofik.h"

namespace {

using Rows = std::array<std::array<double, 7>, 8>;
using Jacobians = std::array<std::array<std::array<double, 6>, 7>, 8>;

// Equal, treating NaN as equal to NaN.
bool same(const double a, const double b) {
  return (std::isnan(a) && std::isnan(b)) || a == b;
}

bool same_rows(const Rows& a, const Rows& b) {
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      if (!same(a[i][j], b[i][j])) return false;
  return true;
}

bool same_jacobians(const Jacobians& a, const Jacobians& b) {
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      for (int k = 0; k < 6; ++k)
        if (!same(a[i][j][k], b[i][j][k])) return false;
  return true;
}

int failures = 0;

void require(const bool ok, const char* what, const char* tuning_name,
             const double q7_sing) {
  if (ok) return;
  std::cerr << "FAIL: " << what << " (" << tuning_name
            << ", q7_sing = " << q7_sing << ")\n";
  ++failures;
}

}  // namespace

int main() {
  // Shoulder-on-S7 pose from the paper, Sec. 8 (also used in
  // test_q5_edges.cpp).
  const std::array<double, 9> roe = {0.0746454, -0.1964604,  0.9776662,
                                     0.281646,  -0.93633263, -0.2096583,
                                     0.9566105, 0.2910058,   -0.0145606};
  const std::array<double, 3> r = {0.89948341, -0.1928922, 0.31960372};

  // Tunings whose limits differ from the Panda default, so a solver that
  // drops them returns different rows than the q7 solver does.
  SolverTuning fr3;
  fr3.limit_preset = LimitPreset::FR3;
  SolverTuning no_limits;
  no_limits.limit_preset = LimitPreset::None;
  SolverTuning wrap_only;
  wrap_only.check_joint_limits = false;
  const JointLimits tight = {{-1.0, -1.0, -1.0, -2.5, -1.0, 0.5, -1.0},
                             {1.0, 1.0, 1.0, -0.5, 1.0, 3.0, 1.0}};
  SolverTuning custom;
  custom.limit_preset = LimitPreset::Custom;
  custom.custom_limits = &tight;
  const std::pair<const char*, SolverTuning> tunings[] = {
      {"FR3", fr3},
      {"None", no_limits},
      {"no bound check", wrap_only},
      {"custom", custom}};

  bool any_differs_from_default = false;
  for (const auto& [name, base] : tunings) {
    for (int k = 0; k < 16; ++k) {
      SolverTuning tuning = base;
      tuning.q7_sing = -2.8 + 0.37 * k;
      Rows expected, got, panda;
      const unsigned int n_expected =
          franka_ik_q7(r, roe, tuning.q7_sing, expected, tuning);
      franka_ik_q7(r, roe, tuning.q7_sing, panda,
                   SolverTuning{tuning.q1_sing});
      any_differs_from_default |= !same_rows(expected, panda);

      // Any locked value: the pose is singular, so it is ignored.
      unsigned int n = franka_ik_q4(r, roe, -1.2, got, tuning);
      require(n == n_expected && same_rows(got, expected), "franka_ik_q4", name,
              tuning.q7_sing);
      n = franka_ik_q5(r, roe, 0.3, got, tuning);
      require(n == n_expected && same_rows(got, expected), "franka_ik_q5", name,
              tuning.q7_sing);
      n = franka_ik_q6(r, roe, 1.4, got, tuning);
      require(n == n_expected && same_rows(got, expected), "franka_ik_q6", name,
              tuning.q7_sing);

      Jacobians J_expected, J_got;
      const unsigned int nJ_expected =
          franka_J_ik_q7(r, roe, tuning.q7_sing, J_expected, expected,
                         Output::JointsAndJacobian, Frame::EndEffector, tuning);
      n = franka_J_ik_q4(r, roe, -1.2, J_got, got, Output::JointsAndJacobian,
                         Frame::EndEffector, tuning);
      require(n == nJ_expected && same_rows(got, expected) &&
                  same_jacobians(J_got, J_expected),
              "franka_J_ik_q4", name, tuning.q7_sing);
      n = franka_J_ik_q5(r, roe, 0.3, J_got, got, Output::JointsAndJacobian,
                         Frame::EndEffector, tuning);
      require(n == nJ_expected && same_rows(got, expected) &&
                  same_jacobians(J_got, J_expected),
              "franka_J_ik_q5", name, tuning.q7_sing);
      n = franka_J_ik_q6(r, roe, 1.4, J_got, got, Output::JointsAndJacobian,
                         Frame::EndEffector, tuning);
      require(n == nJ_expected && same_rows(got, expected) &&
                  same_jacobians(J_got, J_expected),
              "franka_J_ik_q6", name, tuning.q7_sing);
    }
  }
  // Guard against the test going vacuous: the tunings must actually change
  // what the q7 solver returns at this pose.
  if (!any_differs_from_default) {
    std::cerr << "FAIL: no tuning changes the q7 rows; the test proves nothing\n";
    ++failures;
  }
  if (failures) return EXIT_FAILURE;
  std::cout << "type-2 delegation keeps the caller's tuning\n";
  return EXIT_SUCCESS;
}

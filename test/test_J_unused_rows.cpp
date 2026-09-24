// Regression test: every franka_J_ik_* solver NaN-fills the Jacobian and
// joint-angle rows past the count it returns, whatever the caller's arrays
// held before.  franka_J_ik_q4 used to leave Jsols untouched on two of its
// early exits (the fixed-triangle and psi-triangle failures).
//
//   g++ -std=c++17 -O3 -march=native -I. -I/usr/include/eigen3 test/test_J_unused_rows.cpp nanogeofik.cpp -o test_J_unused_rows

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q7 = std::array<double, 7>;
using Jacobians = std::array<std::array<std::array<double, 6>, 7>, 8>;
using Rows = std::array<std::array<double, 7>, 8>;
using JSolver = unsigned int (*)(const std::array<double, 3>&,
                                 const std::array<double, 9>&, double,
                                 Jacobians&, Rows&, Output, Frame,
                                 const SolverTuning&);

}  // namespace

int main() {
  const Q7 lower = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175,
                    -2.8973};
  const Q7 upper = {2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973};
  const JSolver solvers[] = {franka_J_ik_q4, franka_J_ik_q5, franka_J_ik_q6,
                             franka_J_ik_q7, franka_J_ik_swivel};
  const char* names[] = {"franka_J_ik_q4", "franka_J_ik_q5", "franka_J_ik_q6",
                         "franka_J_ik_q7", "franka_J_ik_swivel"};
  std::mt19937_64 rng(20260924);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  bool ok = true;

  for (int s = 0; s < 5; ++s) {
    int stale = 0, empty = 0;
    const int trials = s == 4 ? 2000 : 20000;
    for (int trial = 0; trial < trials; ++trial) {
      // A reachable pose, locked at a value unrelated to it, so that many
      // calls fail to assemble and return early.
      Q7 q, other;
      for (int j = 0; j < 7; ++j) {
        q[j] = lower[j] + (upper[j] - lower[j]) * U(rng);
        other[j] = lower[j] + (upper[j] - lower[j]) * U(rng);
      }
      const Eigen::Matrix4d T = franka_fk(q);
      const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
      const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2),
                                       T(1, 0), T(1, 1), T(1, 2),
                                       T(2, 0), T(2, 1), T(2, 2)};
      const double param = s == 4 ? -PI + 2 * PI * U(rng) : other[3 + s];
      Jacobians J;
      Rows qsols;
      for (auto& row : J)
        for (auto& twist : row) twist.fill(12345.0);
      for (auto& row : qsols) row.fill(12345.0);
      const unsigned int count = solvers[s](
          r, R, param, J, qsols, Output::JointsAndJacobian, Frame::EndEffector,
          SolverTuning{});
      empty += count == 0;
      bool all_nan = true;
      for (unsigned int row = count; row < 8; ++row) {
        for (const auto& twist : J[row])
          for (double v : twist) all_nan &= std::isnan(v);
        for (double v : qsols[row]) all_nan &= std::isnan(v);
      }
      stale += !all_nan;
    }
    std::cout << names[s] << ": " << stale << " of " << trials
              << " calls left rows past the count unfilled (" << empty
              << " returned no solutions)\n";
    ok &= stale == 0;
  }
  if (!ok) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

// The swivel solvers must return in bounded time for any tuning.
//
// The fine search stepped a floating-point q7 across its cell until it
// passed the end. With a q7 range narrow enough, q7 + fine_step rounds back
// to q7 and the loop never ends; and n_fine_search was not validated, so a
// huge value made it effectively unbounded too. Each case runs under a
// watchdog.

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

// Runs both swivel solvers; exits with failure if they take over 10 s.
unsigned run_with_watchdog(const char* name, const SolverTuning& tuning) {
  const Q q = {0.2, 0.4, 0.7, -0.3, 0.0, 1.4, 0.5};
  const Eigen::Matrix4d T = franka_fk(q);
  const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
  const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2),
                                   T(1, 0), T(1, 1), T(1, 2),
                                   T(2, 0), T(2, 1), T(2, 2)};
  const double theta = franka_swivel(q);
  auto task = std::async(std::launch::async, [&] {
    Rows rows;
    Js J;
    const unsigned n = franka_ik_swivel(r, R, theta, rows, tuning);
    const unsigned nj = franka_J_ik_swivel(r, R, theta, J, rows,
                                           Output::JointsAndJacobian,
                                           Frame::EndEffector, tuning);
    return n == nj ? n : 99u;
  });
  if (task.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    std::cerr << "FAIL: " << name << " did not return\n";
    std::_Exit(EXIT_FAILURE);
  }
  const unsigned n = task.get();
  std::cout << name << ": " << n << " rows\n";
  return n;
}

}  // namespace

int main() {
  int failures = 0;

  // A one-ulp q7 range.
  JointLimits narrow = kPandaJointLimits;
  narrow.lower[6] = 0.5;
  narrow.upper[6] = std::nextafter(0.5, 1.0);
  narrow.middle[6] = 0.5;
  SolverTuning tuning;
  tuning.limit_preset = LimitPreset::Custom;
  tuning.custom_limits = &narrow;
  tuning.n_points = 2;
  tuning.n_fine_search = 3;
  if (run_with_watchdog("one-ulp q7 range", tuning) == 99) ++failures;

  // n_fine_search past the maximum is rejected, like n_points.
  SolverTuning huge;
  huge.n_fine_search = 4000000000u;
  if (run_with_watchdog("n_fine_search = 4e9", huge) != 0) ++failures;
  SolverTuning maximal;
  maximal.n_fine_search = 100;
  if (run_with_watchdog("n_fine_search = 100", maximal) == 0) ++failures;

  if (failures) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

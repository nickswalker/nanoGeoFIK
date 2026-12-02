// At a shoulder (type-1) singularity, q2 = 0, only q1 + q3 is determined and
// the solvers fall back to q1 = SolverTuning::q1_sing. The fallback built the
// joint-2 axis as (sin q1_sing, cos q1_sing, 0), which q_from_axes reads back
// as q1 = -q1_sing. The default q1_sing = pi/2 hides this: its two shoulder
// branches are {-pi/2, pi/2} either way.
//
// Generate arms with q2 = 0 and q1 = q1_sing, and require every locked-joint
// solver (and its Jacobian variant) to return that arm.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

double wrap_diff(double a, double b) {
  return std::fabs(std::remainder(a - b, 2.0 * PI));
}

bool recovers(const Rows& rows, unsigned count, const Q& q) {
  for (unsigned i = 0; i < count; ++i) {
    bool match = true;
    for (int j = 0; j < 7 && match; ++j)
      match = std::isfinite(rows[i][j]) && wrap_diff(rows[i][j], q[j]) < 1e-9;
    if (match) return true;
  }
  return false;
}

}  // namespace

int main() {
  std::mt19937_64 rng(7);
  const JointLimits& lim = kPandaJointLimits;
  auto uniform = [&](int j) {
    return std::uniform_real_distribution<double>(lim.lower[j] + 0.05,
                                                  lim.upper[j] - 0.05)(rng);
  };
  int failures = 0, cases = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    Q q;
    for (int j = 0; j < 7; ++j) q[j] = uniform(j);
    q[1] = 0.0;
    SolverTuning tuning;
    tuning.q1_sing = q[0];
    const Eigen::Matrix4d T = franka_fk(q);
    const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
    const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2),
                                     T(1, 0), T(1, 1), T(1, 2),
                                     T(2, 0), T(2, 1), T(2, 2)};
    Rows rows;
    Js J;
    for (int lock = 3; lock < 7; ++lock) {
      unsigned n = 0, nj = 0;
      Rows jrows;
      switch (lock) {
        case 3:
          n = franka_ik_q4(r, R, q[3], rows, tuning);
          nj = franka_J_ik_q4(r, R, q[3], J, jrows, Output::JointsAndJacobian,
                              Frame::EndEffector, tuning);
          break;
        case 4:
          n = franka_ik_q5(r, R, q[4], rows, tuning);
          nj = franka_J_ik_q5(r, R, q[4], J, jrows, Output::JointsAndJacobian,
                              Frame::EndEffector, tuning);
          break;
        case 5:
          n = franka_ik_q6(r, R, q[5], rows, tuning);
          nj = franka_J_ik_q6(r, R, q[5], J, jrows, Output::JointsAndJacobian,
                              Frame::EndEffector, tuning);
          break;
        default:
          n = franka_ik_q7(r, R, q[6], rows, tuning);
          nj = franka_J_ik_q7(r, R, q[6], J, jrows, Output::JointsAndJacobian,
                              Frame::EndEffector, tuning);
      }
      ++cases;
      if (!recovers(rows, n, q) || !recovers(jrows, nj, q)) {
        if (failures++ < 5)
          std::cerr << "lock q" << lock + 1 << " trial " << trial
                    << ": q1_sing = " << q[0] << " arm not recovered\n";
      }
    }
  }
  if (failures) {
    std::cerr << "FAIL: " << failures << "/" << cases
              << " shoulder-singular arms not recovered\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS: " << cases << " shoulder-singular arms recovered\n";
  return EXIT_SUCCESS;
}

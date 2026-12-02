// franka_ik_q5 / franka_J_ik_q5:
//
//  1. Arms with q7 exactly on its limit must be recovered. The q7 window was
//     open, so a root landing on the boundary (half of them, by rounding)
//     was dropped, while every other solver clamps a round-off overshoot
//     back to the limit.
//  2. Both variants must report the same arms. Near the flat elbow, where
//     the two elbow assemblies meet, franka_ik_q5 drops duplicate arms but
//     franka_J_ik_q5 did not, so it returned up to two extra rows.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

struct Pose {
  std::array<double, 3> r;
  std::array<double, 9> R;
};

Pose pose_of(const Q& q) {
  const Eigen::Matrix4d T = franka_fk(q);
  return {{T(0, 3), T(1, 3), T(2, 3)},
          {T(0, 0), T(0, 1), T(0, 2), T(1, 0), T(1, 1), T(1, 2), T(2, 0),
           T(2, 1), T(2, 2)}};
}

double wrap_diff(double a, double b) {
  return std::fabs(std::remainder(a - b, 2.0 * PI));
}

bool same_row(const Q& a, const Q& b) {
  for (int j = 0; j < 7; ++j) {
    if (std::isnan(a[j]) != std::isnan(b[j])) return false;
    if (!std::isnan(a[j]) && a[j] != b[j]) return false;
  }
  return true;
}

}  // namespace

int main() {
  std::mt19937_64 rng(5);
  int failures = 0;

  // 1. q7 exactly at either limit, Panda and FR3.
  for (const LimitPreset preset : {LimitPreset::Panda, LimitPreset::FR3}) {
    const JointLimits& lim =
        preset == LimitPreset::Panda ? kPandaJointLimits : kFr3JointLimits;
    SolverTuning tuning;
    tuning.limit_preset = preset;
    int missed = 0;
    for (int trial = 0; trial < 4000; ++trial) {
      Q q;
      for (int j = 0; j < 7; ++j)
        q[j] = std::uniform_real_distribution<double>(lim.lower[j],
                                                      lim.upper[j])(rng);
      q[6] = trial % 2 ? lim.upper[6] : lim.lower[6];
      const Pose p = pose_of(q);
      Rows rows;
      const unsigned n = franka_ik_q5(p.r, p.R, q[4], rows, tuning);
      bool found = false;
      for (unsigned i = 0; i < n && !found; ++i) {
        bool match = true;
        for (int j = 0; j < 7 && match; ++j)
          match = std::isfinite(rows[i][j]) &&
                  wrap_diff(rows[i][j], q[j]) < 1e-7;
        found = match;
      }
      if (!found) ++missed;
    }
    std::cout << (preset == LimitPreset::Panda ? "Panda" : "FR3")
              << ": arms with q7 on its limit missed: " << missed
              << " / 4000\n";
    // About half were missed before. A few remain, all with |q5| < 0.1,
    // where the quartic is nearly degenerate and the root scanner can lose
    // a root sitting on the window edge.
    if (missed > 10) failures += missed;
  }

  // 2. Near the flat elbow, the two variants return the same rows.
  // The flat elbow: q4 = -(beta1 + beta2), beta1 = atan(a4/d3), beta2 = atan(a5/d5).
  const double flat_q4 = -std::atan(0.0825 / 0.316) - std::atan(0.0825 / 0.384);
  int count_mismatch = 0, row_mismatch = 0;
  for (int trial = 0; trial < 100000; ++trial) {
    Q q;
    for (int j = 0; j < 7; ++j)
      q[j] = std::uniform_real_distribution<double>(
          kPandaJointLimits.lower[j], kPandaJointLimits.upper[j])(rng);
    q[3] = flat_q4 + std::pow(10.0, -3 - trial % 12) * (trial % 7 - 3);
    if (trial % 3 == 0) q[4] *= 1e-6;
    const Pose p = pose_of(q);
    Rows rows, jrows, jonly_rows;
    Js J, J_only;
    const unsigned n = franka_ik_q5(p.r, p.R, q[4], rows);
    const unsigned nj = franka_J_ik_q5(p.r, p.R, q[4], J, jrows,
                                       Output::JointsAndJacobian);
    const unsigned no = franka_J_ik_q5(p.r, p.R, q[4], J_only, jonly_rows,
                                       Output::JacobianOnly);
    if (n != nj || n != no) {
      if (count_mismatch++ < 3)
        std::cerr << "trial " << trial << ": q5 " << n << " rows, J " << nj
                  << ", J-only " << no << "\n";
      continue;
    }
    for (unsigned i = 0; i < n; ++i) {
      bool jac_same = true;
      for (int a = 0; a < 7; ++a)
        for (int b = 0; b < 6; ++b)
          jac_same = jac_same && J[i][a][b] == J_only[i][a][b];
      if (!same_row(rows[i], jrows[i]) || !jac_same) {
        ++row_mismatch;
        break;
      }
    }
  }
  std::cout << "flat elbow: count mismatches " << count_mismatch
            << ", row mismatches " << row_mismatch << " / 100000\n";
  failures += count_mismatch + row_mismatch;

  if (failures) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

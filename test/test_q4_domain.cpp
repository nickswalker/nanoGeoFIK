// franka_ik_q4 / franka_J_ik_q4 domain handling.
//
//  1. Every row they return must assemble the requested pose. Infeasible q4
//     requests used to come back as eight rows: the wrist-circle cosine was
//     only checked against +1, so a value below -1 produced a NaN q7 but
//     finite (and wrong) Jacobians, and a 1e-5 slack on the fixed-triangle
//     and wrist-circle checks admitted arms off the pose by ~1e-4.
//  2. With joint limits off, positive q4 must work too. s4 was normalized by
//     |sin(gamma2)|, which flips its direction when q4 > 0.
//  3. The generating arm must be recovered when q5 = +-pi/2 exactly. The
//     gamma test there had no round-off allowance, unlike franka_ik_q7's.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

constexpr double kPoseTol = 1e-9;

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

double pose_error(const Q& q, const Pose& p) {
  const Pose a = pose_of(q);
  double e = 0;
  for (int i = 0; i < 3; ++i) e = std::max(e, std::fabs(a.r[i] - p.r[i]));
  for (int i = 0; i < 9; ++i) e = std::max(e, std::fabs(a.R[i] - p.R[i]));
  return e;
}

double wrap_diff(double a, double b) {
  return std::fabs(std::remainder(a - b, 2.0 * PI));
}

bool all_finite(const Q& q) {
  for (double v : q)
    if (!std::isfinite(v)) return false;
  return true;
}

int failures = 0;
void fail(const char* what, const Q& q, double lock) {
  if (failures++ < 8) {
    std::cerr << what << " q4=" << lock << " q={";
    for (double v : q) std::cerr << v << " ";
    std::cerr << "}\n";
  }
}

// Every returned row is finite and reproduces the pose, under no limits.
// The Jacobian variant agrees on the count, and its Jacobians have unit axes.
void check_valid_rows(const Pose& p, double q4, const Q& source) {
  SolverTuning none;
  none.limit_preset = LimitPreset::None;
  Rows rows, jrows;
  Js J, J_only;
  const unsigned n = franka_ik_q4(p.r, p.R, q4, rows, none);
  const unsigned nj = franka_J_ik_q4(p.r, p.R, q4, J, jrows,
                                     Output::JointsAndJacobian,
                                     Frame::EndEffector, none);
  const unsigned no = franka_J_ik_q4(p.r, p.R, q4, J_only, jrows,
                                     Output::JacobianOnly, Frame::EndEffector,
                                     none);
  if (n != nj || n != no) fail("count mismatch between q4 variants", source, q4);
  for (unsigned i = 0; i < n; ++i) {
    if (!all_finite(rows[i]) || pose_error(rows[i], p) > kPoseTol) {
      fail("returned row does not reproduce the pose", source, q4);
      return;
    }
    for (int j = 0; j < 7; ++j) {
      const auto& a = J_only[i][j];
      const double norm = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      if (!(std::fabs(norm - 1.0) < 1e-9)) {
        fail("JacobianOnly row has a non-unit joint axis", source, q4);
        return;
      }
    }
  }
}

// A returned row reproduces the pose and lies within joint_tol of the arm.
bool recovers(const Pose& p, const Q& q, const SolverTuning& tuning,
              double joint_tol) {
  Rows rows;
  const unsigned n = franka_ik_q4(p.r, p.R, q[3], rows, tuning);
  for (unsigned i = 0; i < n; ++i) {
    bool match = all_finite(rows[i]) && pose_error(rows[i], p) < kPoseTol;
    for (int j = 0; j < 7 && match; ++j)
      match = wrap_diff(rows[i][j], q[j]) < joint_tol;
    if (match) return true;
  }
  return false;
}

}  // namespace

int main() {
  std::mt19937_64 rng(4);
  std::uniform_real_distribution<double> angle(-PI, PI);
  const JointLimits& lim = kPandaJointLimits;
  auto in_limits = [&](int j) {
    return std::uniform_real_distribution<double>(lim.lower[j],
                                                  lim.upper[j])(rng);
  };

  // 1. Random reachable poses paired with random q4: valid rows only.
  for (int trial = 0; trial < 20000; ++trial) {
    Q q;
    for (int j = 0; j < 7; ++j) q[j] = in_limits(j);
    check_valid_rows(pose_of(q), in_limits(3), q);
  }
  // Found by fuzzing: the wrist-circle cosine falls below -1.
  check_valid_rows({{-0.045970058505803178, 0.087795900089933029,
                     0.20246271689898226},
                    {-0.015646328290083278, -0.99937722730561807,
                     -0.031628309375840567, -0.32709461089530878,
                     0.035007602022034151, -0.94434293735057562,
                     0.94486205762232056, -0.0044300500676416332,
                     -0.32743864573704906}},
                   -1.2120692030532527, Q{});
  // Found by fuzzing: inside the old 1e-5 wrist-circle slack.
  check_valid_rows({{-0.3618679360177629, -0.1952829857294438,
                     0.42539391826399553},
                    {0.46904172872049643, 0.10799688000277485,
                     -0.87654807662133072, -0.85930301520656849,
                     -0.17339682394255673, -0.48117758624392898,
                     -0.20395633056070611, 0.97891277208763605,
                     0.011471698562626198}},
                   -3.069811705123775, Q{});
  const int invalid = failures;

  // 2. Without limits, any q4 (including q4 > 0) recovers its arm.
  SolverTuning none;
  none.limit_preset = LimitPreset::None;
  int missed_unlimited = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    Q q;
    for (int j = 0; j < 7; ++j) q[j] = angle(rng);
    const Pose p = pose_of(q);
    check_valid_rows(p, q[3], q);
    if (!recovers(p, q, none, 1e-7)) ++missed_unlimited;
  }

  // 3. q5 exactly +-pi/2 under the default Panda limits. This is a double
  // root of the gamma cone test: round-off of ~1e-13 in its sine becomes
  // ~1e-6 in the angle, so the rows reproduce the pose exactly but the
  // joints only to ~1e-5 (franka_ik_q7 behaves the same here).
  int missed_q5 = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    Q q;
    for (int j = 0; j < 7; ++j) q[j] = in_limits(j);
    q[4] = trial % 2 ? PI / 2 : -PI / 2;
    if (!recovers(pose_of(q), q, SolverTuning{}, 1e-4)) ++missed_q5;
  }

  std::cout << "invalid-row failures (random q4): " << invalid
            << "\ninvalid-row failures (unlimited): " << failures - invalid
            << "\nunlimited arms missed: " << missed_unlimited << " / 20000"
            << "\nq5 = +-pi/2 arms missed: " << missed_q5 << " / 4000\n";
  // A handful of uniformly sampled unlimited arms sit on genuine
  // singularities; anything systematic shows up as hundreds.
  // An arm with a joint within ~1e-5 of its limit can lose that joint to
  // the limit check at the tangency; allow a few.
  if (failures || missed_unlimited > 20 || missed_q5 > 4) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

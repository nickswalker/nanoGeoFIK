// franka_ik_q6 / franka_J_ik_q6 near the wrist-parallel configurations,
// q6 near 0 or pi.
//
// The closed form cancels O(a7/sin(q6)) terms, and the parallel construction
// pins q6 to exactly 0 or pi with 1e-5 of slack, so rows came back up to
// 0.4 m off the pose (when the parallel construction failed and the closed
// form took over), ~1e-6 m off just outside the sliver, and with q6 different
// from the request. Every returned row must now reproduce the pose, carry
// exactly the requested q6, and match between the two variants, and the
// generating arm must almost always be among them.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

// The closed form outside the band is good to ~5e-11; polished rows to ~1e-14.
constexpr double kPoseTol = 1e-10;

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

int failures = 0;
void fail(const char* what, double q6, double detail) {
  if (failures++ < 8)
    std::cerr << what << " (q6=" << q6 << "): " << detail << "\n";
}

// Every row valid, both variants agree. Returns whether `source` was found.
bool check(const Pose& p, double q6, const Q* source) {
  SolverTuning none;
  none.limit_preset = LimitPreset::None;
  Rows rows, jrows, jonly_rows;
  Js J, J_only;
  const unsigned n = franka_ik_q6(p.r, p.R, q6, rows, none);
  const unsigned nj = franka_J_ik_q6(p.r, p.R, q6, J, jrows,
                                     Output::JointsAndJacobian,
                                     Frame::EndEffector, none);
  const unsigned no = franka_J_ik_q6(p.r, p.R, q6, J_only, jonly_rows,
                                     Output::JacobianOnly, Frame::EndEffector,
                                     none);
  if (n != nj || n != no) fail("variant count mismatch", q6, n);
  bool found = false;
  for (unsigned i = 0; i < n; ++i) {
    const double e = pose_error(rows[i], p);
    if (!(e <= kPoseTol)) fail("row off the pose", q6, e);
    if (rows[i][5] != q6) fail("q6 differs from the request", q6, rows[i][5]);
    if (i < nj) {
      for (int j = 0; j < 7; ++j)
        // The separately compiled closed forms can differ by round-off.
        if (!(std::abs(jrows[i][j] - rows[i][j]) <= (j == 5 ? 0.0 : 1e-15))) {
          fail("J variant row differs", q6, jrows[i][j] - rows[i][j]);
          break;
        }
      const auto ref = J_from_q(rows[i]);
      double dj = 0;
      for (int a = 0; a < 7; ++a)
        for (int b = 0; b < 6; ++b)
          dj = std::max(dj, std::fabs(J_only[i][a][b] - ref[a][b]));
      if (!(dj < 1e-9)) fail("Jacobian differs from J_from_q", q6, dj);
    }
    if (source) {
      double d = 0;
      for (int j = 0; j < 7; ++j)
        d = std::max(d, wrap_diff(rows[i][j], (*source)[j]));
      if (d < 1e-6) found = true;
    }
  }
  return found;
}

}  // namespace

int main() {
  // Found by fuzzing: the parallel construction failed and the closed form
  // returned four in-limit rows 0.25-0.4 m off the pose.
  {
    const Q q = {2.6105232620026468, -0.6256314804725176, -1.5299247440927486,
                 -0.25916316800511696, -0.15705299650030247,
                 3.1415926535595813, 0.9129909436653838};
    check(pose_of(q), q[5], &q);
  }
  // Found by fuzzing: at q6 = 0 exactly, every row was 1.5e-5 m off.
  {
    const Q q = {-0.77735930920319873, -0.070069752446599631,
                 -1.0383419395652558, -0.24573617550687787,
                 -1.8131103086526692, 0, 1.3422220968031775};
    check(pose_of(q), 0.0, &q);
  }
  const int fixed_failures = failures;

  std::mt19937_64 rng(6);
  const JointLimits& lim = kPandaJointLimits;
  int total_missed = 0, total = 0;
  for (const double s :
       {0.0, 1e-12, 1e-9, 1e-7, 1e-5, 3e-5, 1e-4, 1e-3, 3e-3, 2e-2}) {
    int missed = 0;
    for (int trial = 0; trial < 3000; ++trial) {
      Q q;
      for (int j = 0; j < 7; ++j)
        q[j] = std::uniform_real_distribution<double>(lim.lower[j],
                                                      lim.upper[j])(rng);
      q[5] = trial % 2 ? PI - s : s;
      if (!check(pose_of(q), q[5], &q)) ++missed;
    }
    std::cout << "|sin q6| = " << s << ": generating arm missed " << missed
              << " / 3000\n";
    total_missed += missed;
    total += 3000;
  }
  std::cout << "row failures: " << failures << " (fuzzed cases "
            << fixed_failures << ")\n";
  // At sin(q6) ~ 1e-9 .. 1e-5 the two constructions between them still lose
  // ~0.1% of arms; the rows they do return are exact.
  if (failures || total_missed * 1000 > total) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

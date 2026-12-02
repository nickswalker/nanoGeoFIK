// The swivel solvers, franka_ik_swivel() and franka_J_ik_swivel(), direct and
// planned.
//
// They used to interpolate q7 between sweep samples, so returned arms missed
// the requested swivel by up to 0.045 rad, and recovered the configuration a
// pose came from in under 10% of random trials; they searched only the
// elbow-up assembly, so elbow-down arms (q4 above about -0.46) were never
// found; and the stereographic reference jumped by 90 degrees as the wrist
// passed below the shoulder.  Now:
//  - every returned arm holds the requested swivel to 1e-9 rad and reaches
//    the pose;
//  - the source configuration is among the returned arms in at least 98% of
//    random trials, elbow-up and elbow-down, and in all but 0.2% of those
//    with room for it.  Some poses have more than four arms at a swivel,
//    which the 8 rows cannot hold, and a few an elbow so nearly straight
//    that the swivel is ill-conditioned;
//  - the swivel is continuous through the old pole;
//  - the Jacobian variant returns the same rows and their Jacobians;
//  - a SwivelPlan solves exactly as the direct call does.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

int failures = 0;
void require(const bool ok, const char* what) {
  if (ok) return;
  if (failures < 20) std::cerr << "FAIL: " << what << "\n";
  ++failures;
}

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

bool finite(const Q& q) {
  for (double v : q)
    if (!std::isfinite(v)) return false;
  return true;
}

bool same(const double a, const double b) {
  return a == b || (std::isnan(a) && std::isnan(b));
}

bool same_rows(const Rows& a, const Rows& b) {
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      if (!same(a[i][j], b[i][j])) return false;
  return true;
}

bool same_Js(const Js& a, const Js& b) {
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      for (int k = 0; k < 6; ++k)
        if (!same(a[i][j][k], b[i][j][k])) return false;
  return true;
}

bool all_nan(const Rows& rows) {
  for (const Q& row : rows)
    for (double v : row)
      if (!std::isnan(v)) return false;
  return true;
}

// Checks every row of one solve; true if `source` is among them.
bool check_rows(const Pose& p, const double theta, const Rows& rows,
                const unsigned n, const Q& source) {
  require(n % 2 == 0 && n <= 8, "odd or excess row count");
  bool recovered = false;
  for (unsigned i = 0; i < n; ++i) {
    const Q& q = rows[i];
    for (int j = 0; j < 7; ++j)
      require(std::isnan(q[j]) || (q[j] >= kPandaJointLimits.lower[j] &&
                                   q[j] <= kPandaJointLimits.upper[j]),
              "row outside the Panda limits");
    if (!finite(q)) continue;
    require(std::fabs(std::remainder(franka_swivel(q) - theta, 2 * M_PI)) <=
                1e-9,
            "row misses the requested swivel");
    const Eigen::Matrix4d T = franka_fk(q);
    double error = 0;
    for (int a = 0; a < 3; ++a) {
      error = std::max(error, std::fabs(T(a, 3) - p.r[a]));
      for (int b = 0; b < 3; ++b)
        error = std::max(error, std::fabs(T(a, b) - p.R[3 * a + b]));
    }
    require(error <= 1e-9, "row misses the pose");
    double distance = 0;
    for (int j = 0; j < 7; ++j)
      distance = std::max(distance, std::fabs(q[j] - source[j]));
    recovered = recovered || distance <= 1e-6;
  }
  return recovered;
}

}  // namespace

int main() {
  const JointLimits& L = kPandaJointLimits;
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<double> unit(0, 1);

  // Random arms, elbow-up and elbow-down; the planned solve must match the
  // direct one bit for bit, Jacobians included.
  for (const bool elbow_down : {false, true}) {
    const int trials = 1000;
    int recovered = 0, missed_with_room = 0;
    for (int t = 0; t < trials; ++t) {
      Q q;
      for (int j = 0; j < 7; ++j)
        q[j] = L.lower[j] + (L.upper[j] - L.lower[j]) * unit(rng);
      if (elbow_down) q[3] = -0.07 - 0.35 * unit(rng);
      const Pose p = pose_of(q);
      const double theta = franka_swivel(q);
      Rows rows;
      const unsigned n = franka_ik_swivel(p.r, p.R, theta, rows);
      const bool found = check_rows(p, theta, rows, n, q);
      recovered += found;
      missed_with_room += !found && n < 8;

      Js J, J_planned;
      Rows J_rows, J_rows_planned, planned;
      const unsigned nJ = franka_J_ik_swivel(p.r, p.R, theta, J, J_rows,
                                             Output::JointsAndJacobian);
      bool ok = nJ == n && same_rows(J_rows, rows);
      for (unsigned i = 0; ok && i < 8; ++i) {
        if (i >= nJ) continue;
        // The Jacobian of the row before limits: compare where it is whole.
        if (!finite(rows[i])) continue;
        const auto expected = J_from_q(rows[i]);
        for (int j = 0; j < 7; ++j)
          for (int k = 0; k < 6; ++k)
            ok = ok && std::fabs(J[i][j][k] - expected[j][k]) <= 1e-12;
      }
      require(ok, "Jacobian variant disagrees with the joint solver");

      const SwivelPlan plan = franka_plan_swivel(p.r, p.R);
      const SwivelPlan copy = plan;
      for (const double th : {theta, theta + 0.3, -2.0}) {
        Rows direct;
        const unsigned nd = franka_ik_swivel(p.r, p.R, th, direct);
        const unsigned np = franka_ik_swivel(copy, th, planned);
        require(np == nd && same_rows(planned, direct),
                "planned solve differs from the direct one");
        Js J_direct;
        Rows J_rows_direct;
        const unsigned nJd = franka_J_ik_swivel(
            p.r, p.R, th, J_direct, J_rows_direct, Output::JointsAndJacobian,
            Frame::Flange);
        const unsigned nJp =
            franka_J_ik_swivel(plan, th, J_planned, J_rows_planned,
                               Output::JointsAndJacobian, Frame::Flange);
        require(nJp == nJd && same_rows(J_rows_planned, J_rows_direct) &&
                    same_Js(J_planned, J_direct),
                "planned Jacobian solve differs from the direct one");
      }
    }
    std::cout << (elbow_down ? "elbow-down" : "uniform") << ": recovered "
              << recovered << "/" << trials << " (" << missed_with_room
              << " missed with rows to spare)\n";
    require(recovered >= 0.98 * trials, "too few configurations recovered");
    require(missed_with_room <= 0.002 * trials,
            "configurations missed with rows to spare");
  }

  // Through the old pole of the stereographic reference: the wrist just
  // below the shoulder, and a little further down.
  {
    const Q a = {0, 0.999317466, 0, -3.07, 0, 0, 0};
    Q b = a;
    b[1] -= 2e-4;
    const double jump =
        std::fabs(std::remainder(franka_swivel(a) - franka_swivel(b), 2 * M_PI));
    require(jump < 1e-2, "swivel jumps at the stereographic pole");
    for (const Q& q : {a, b}) {
      const Pose p = pose_of(q);
      Rows rows;
      const unsigned n = franka_ik_swivel(p.r, p.R, franka_swivel(q), rows);
      require(check_rows(p, franka_swivel(q), rows, n, q),
              "pole configuration not recovered");
    }
  }

  // A plan keeps its own copy of custom limits.
  {
    const Q q = {0.2, -0.3, 0.1, -2.0, 0.4, 2.0, 2.5};
    const Pose p = pose_of(q);
    SolverTuning custom;
    custom.limit_preset = LimitPreset::Custom;
    Rows before, after;
    SwivelPlan plan;
    {
      JointLimits limits = kPandaJointLimits;
      limits.upper[6] = 2.0;  // excludes q7 = 2.5
      custom.custom_limits = &limits;
      plan = franka_plan_swivel(p.r, p.R, custom);
      franka_ik_swivel(plan, franka_swivel(q), before);
      limits = kPandaJointLimits;  // the caller reuses its object
    }
    franka_ik_swivel(plan, franka_swivel(q), after);
    require(same_rows(before, after), "plan followed the caller's limits");
    bool q7_excluded = true;
    for (const Q& row : after)
      q7_excluded = q7_excluded && !(row[6] > 2.0);
    require(q7_excluded, "plan ignored its custom limits");
  }

  // Plans that cannot solve: no rows, all NaN.
  {
    const Q q = {0.1, -0.5, 0.2, -2.0, 0.3, 1.8, 0.4};
    const Pose p = pose_of(q);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Rows rows;
    Js J;
    require(franka_ik_swivel(SwivelPlan(), 0.0, rows) == 0 && all_nan(rows),
            "default plan returned rows");
    const SwivelPlan plan = franka_plan_swivel(p.r, p.R);
    require(franka_ik_swivel(plan, nan, rows) == 0 && all_nan(rows),
            "NaN theta returned rows");
    require(franka_J_ik_swivel(plan, 1e30, J, rows,
                               Output::JointsAndJacobian) == 0 &&
                all_nan(rows),
            "1e30 theta returned Jacobian rows");
    require(franka_J_ik_swivel(plan, franka_swivel(q), J, rows,
                               Output::JointsAndJacobian, Frame::Link3) == 0 &&
                all_nan(rows),
            "unsupported Jacobian frame returned rows");
    std::array<double, 3> far = p.r;
    far[0] += 2.0;
    require(franka_ik_swivel(franka_plan_swivel(far, p.R), 0.0, rows) == 0 &&
                all_nan(rows),
            "unreachable pose returned rows");
    std::array<double, 9> reflected = p.R;
    for (int i = 0; i < 3; ++i) reflected[3 * i] = -reflected[3 * i];
    require(franka_ik_swivel(franka_plan_swivel(p.r, reflected), 0.0, rows) ==
                    0 &&
                all_nan(rows),
            "reflected rotation returned rows");
    SolverTuning bad;
    bad.n_points = 1;
    require(franka_ik_swivel(franka_plan_swivel(p.r, p.R, bad), 0.0, rows) ==
                    0 &&
                all_nan(rows),
            "invalid tuning returned rows");
  }

  if (failures) {
    std::cerr << failures << " failures\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

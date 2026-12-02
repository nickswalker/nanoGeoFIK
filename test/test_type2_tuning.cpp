// At the type-2 singularity (axis 7 through the shoulder, to within the
// solvers' 1e-5 m band) the q4, q5 and q6 solvers, and their Jacobian
// variants, must honour the locked joint. They used to hand the pose to the
// q7 solver at q7_sing and return its rows whatever the locked value, so a
// caller asking for q4 = -1.2 got rows with some other q4.
//
// Along the self-motion q4, q5 and q6 change by at most a few 1e-4 rad here,
// so most locked values are unreachable and must return 0 rows; a reachable
// value must return rows that hold it exactly and reproduce the pose, with
// the caller's tuning (limits, q1_sing) applied.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Jacobians = std::array<std::array<std::array<double, 6>, 7>, 8>;

int failures = 0;
void require(const bool ok, const char* what, const char* tuning_name,
             const double distance, const int locked) {
  if (ok) return;
  if (failures < 20)
    std::cerr << "FAIL: " << what << " (" << tuning_name << ", " << distance
              << " m from the singularity, q" << locked + 1 << " locked)\n";
  ++failures;
}

unsigned solve(const int locked, const std::array<double, 3>& r,
               const std::array<double, 9>& R, const double value, Rows& rows,
               const SolverTuning& tuning) {
  switch (locked) {
    case 3:
      return franka_ik_q4(r, R, value, rows, tuning);
    case 4:
      return franka_ik_q5(r, R, value, rows, tuning);
    default:
      return franka_ik_q6(r, R, value, rows, tuning);
  }
}

unsigned solve_J(const int locked, const std::array<double, 3>& r,
                 const std::array<double, 9>& R, const double value,
                 Jacobians& J, Rows& rows, const SolverTuning& tuning) {
  const Output out = Output::JointsAndJacobian;
  const Frame frame = Frame::EndEffector;
  switch (locked) {
    case 3:
      return franka_J_ik_q4(r, R, value, J, rows, out, frame, tuning);
    case 4:
      return franka_J_ik_q5(r, R, value, J, rows, out, frame, tuning);
    default:
      return franka_J_ik_q6(r, R, value, J, rows, out, frame, tuning);
  }
}

bool same(const double a, const double b) {
  return (std::isnan(a) && std::isnan(b)) || a == b;
}

bool all_nan(const Rows& rows) {
  for (const auto& row : rows)
    for (double v : row)
      if (!std::isnan(v)) return false;
  return true;
}

}  // namespace

int main() {
  // The shoulder-on-S7 pose from the paper, Sec. 8, made exactly singular:
  // the rotation orthonormalized and the wrist placed on the shoulder's line
  // along the approach axis k. Then moved off that line by `distance`.
  Eigen::Matrix3d M;
  M << 0.0746454, -0.1964604, 0.9776662, 0.281646, -0.93633263, -0.2096583,
      0.9566105, 0.2910058, -0.0145606;
  const Eigen::HouseholderQR<Eigen::Matrix3d> qr(M);
  Eigen::Matrix3d basis = qr.householderQ();
  for (int c = 0; c < 3; ++c)
    if (basis.col(c).dot(M.col(c)) < 0) basis.col(c) *= -1;
  std::array<double, 9> R;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) R[3 * i + j] = basis(i, j);
  const Eigen::Vector3d k = basis.col(2);
  const Eigen::Vector3d shoulder(0, 0, 0.333);
  const double along =
      (Eigen::Vector3d(0.89948341, -0.1928922, 0.31960372) - shoulder).dot(k);
  const Eigen::Vector3d off = k.cross(Eigen::Vector3d::UnitZ()).normalized();

  SolverTuning none;
  none.limit_preset = LimitPreset::None;
  SolverTuning fr3;
  fr3.limit_preset = LimitPreset::FR3;
  SolverTuning wrap_only;
  wrap_only.check_joint_limits = false;
  const JointLimits tight = {{-1.0, -1.0, -1.0, -2.5, -1.0, 0.5, -1.0},
                             {1.0, 1.0, 1.0, -0.5, 1.0, 3.0, 1.0},
                             {0.0, 0.0, 0.0, -1.5, 0.0, 1.75, 0.0}};
  SolverTuning custom;
  custom.limit_preset = LimitPreset::Custom;
  custom.custom_limits = &tight;
  SolverTuning q1_sing;
  q1_sing.limit_preset = LimitPreset::None;
  q1_sing.q1_sing = 0.4;
  const std::pair<const char*, SolverTuning> tunings[] = {
      {"None", none},     {"Panda", SolverTuning{}},
      {"FR3", fr3},       {"no bound check", wrap_only},
      {"custom", custom}, {"q1_sing", q1_sing}};

  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> uniform(-2.8, 2.8);
  int reachable = 0, limits_changed_rows = 0;
  for (const double distance : {0.0, 1e-9, 1e-7, 1e-6, 5e-6, 9.9e-6}) {
    const Eigen::Vector3d p = shoulder + along * k + distance * off;
    const std::array<double, 3> r = {p[0], p[1], p[2]};
    for (int trial = 0; trial < 12; ++trial) {
      // Reachable values: those of the q7 solver's arms at some q7.
      Rows arms;
      const unsigned n_arms = franka_ik_q7(r, R, uniform(rng), arms, none);
      for (unsigned arm = 0; arm < n_arms; arm += 2) {
        for (const int locked : {3, 4, 5}) {
          const double value = arms[arm][locked];
          SolverTuning raw_tuning = none;
          raw_tuning.q7_sing = uniform(rng);
          Rows raw;
          const unsigned n_raw = solve(locked, r, R, value, raw, raw_tuning);
          ++reachable;
          require(n_raw > 0, "reachable lock returned no rows", "None",
                  distance, locked);
          for (const auto& [name, base] : tunings) {
            SolverTuning tuning = base;
            tuning.q7_sing = raw_tuning.q7_sing;
            Rows rows;
            const unsigned n = solve(locked, r, R, value, rows, tuning);
            require(n > 0, "reachable lock returned no rows", name, distance,
                    locked);
            for (unsigned i = 0; i < n; ++i) {
              const Q& q = rows[i];
              // The lock, exactly (limits may only replace it with NaN).
              require(
                  std::isnan(q[locked]) ||
                      std::fabs(std::remainder(q[locked] - value, 2 * PI)) <=
                          1e-12,
                  "row does not hold the locked value", name, distance, locked);
              bool finite = true;
              for (double v : q) finite = finite && std::isfinite(v);
              if (finite) {
                const Eigen::Matrix4d T = franka_fk(q);
                double error = 0;
                for (int a = 0; a < 3; ++a) {
                  error = std::max(error, std::fabs(T(a, 3) - r[a]));
                  for (int b = 0; b < 3; ++b)
                    error = std::max(error, std::fabs(T(a, b) - R[3 * a + b]));
                }
                require(error <= 1e-10, "row misses the pose", name, distance,
                        locked);
              }
              // The caller's limits.
              if (tuning.limit_preset != LimitPreset::None &&
                  tuning.check_joint_limits) {
                const JointLimits& lim =
                    tuning.limit_preset == LimitPreset::FR3 ? kFr3JointLimits
                    : tuning.limit_preset == LimitPreset::Custom
                        ? tight
                        : kPandaJointLimits;
                for (int j = 0; j < 7; ++j)
                  require(std::isnan(q[j]) ||
                              (q[j] >= lim.lower[j] && q[j] <= lim.upper[j]),
                          "row outside the caller's limits", name, distance,
                          locked);
              }
              for (int j = 0; j < 7; ++j)
                if (std::isnan(q[j]) != std::isnan(raw[i][j]))
                  ++limits_changed_rows;
            }
            if (base.q1_sing == 0.4)
              for (unsigned i = 0; i < n; i += 2)
                if (std::fabs(std::sin(rows[i][1])) <= 1e-8)
                  require(rows[i][0] == 0.4, "q1_sing not applied", name,
                          distance, locked);

            // The Jacobian variant: the same rows, and the Jacobians of the
            // rows before limits were applied.
            Jacobians J;
            Rows J_rows;
            const unsigned nJ = solve_J(locked, r, R, value, J, J_rows, tuning);
            bool ok = nJ == n;
            for (unsigned i = 0; ok && i < 8; ++i)
              for (int j = 0; j < 7; ++j)
                ok = ok && same(J_rows[i][j], rows[i][j]);
            for (unsigned i = 0; ok && i < nJ; ++i) {
              const auto expected = J_from_q(raw[i], Frame::EndEffector);
              for (int j = 0; j < 7; ++j)
                for (int c = 0; c < 6; ++c)
                  ok = ok && std::fabs(J[i][j][c] - expected[j][c]) <= 1e-12;
            }
            require(ok, "Jacobian variant disagrees", name, distance, locked);

            // An unreachable value: no rows.
            Rows none_rows;
            const unsigned n_off =
                solve(locked, r, R, value + 1e-2, none_rows, tuning);
            require(n_off == 0 && all_nan(none_rows),
                    "unreachable lock returned rows", name, distance, locked);
            const unsigned nJ_off =
                solve_J(locked, r, R, value + 1e-2, J, none_rows, tuning);
            require(nJ_off == 0 && all_nan(none_rows),
                    "unreachable lock returned Jacobian rows", name, distance,
                    locked);
          }
        }
      }
    }
  }
  // Guard against the test going vacuous.
  if (reachable < 300) {
    std::cerr << "FAIL: only " << reachable << " reachable cases\n";
    ++failures;
  }
  if (limits_changed_rows == 0) {
    std::cerr << "FAIL: no tuning changed any row; limits untested\n";
    ++failures;
  }
  if (failures) {
    std::cerr << failures << " failures\n";
    return EXIT_FAILURE;
  }
  std::cout << reachable << " reachable locks honoured\nPASS\n";
  return EXIT_SUCCESS;
}

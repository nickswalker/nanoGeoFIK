// Regressions found by an external review of the swivel and q6 solvers.
//
// 1. A swivel root on a steep crossing, where regula falsi leaves both ends
//    of the bracket far from theta for a few steps, was taken for a jump of
//    the swivel and dropped.
// 2. franka_plan_swivel() copied tuning.custom_limits whatever the preset,
//    so a stale pointer the preset says to ignore was read.
// 3. franka_ik_swivel_nearest() allocated on every call (stable_sort).
// 4. franka_ik_q6() and franka_J_ik_q6() assembled poses up to ~10 um out of
//    reach into rows that miss them by as much.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>

#include "nanogeofik.h"

namespace {

std::size_t allocations = 0;

using Q = std::array<double, 7>;

int failures = 0;
void require(const bool ok, const char* what) {
  if (ok) return;
  std::cerr << "FAIL: " << what << "\n";
  ++failures;
}

struct Pose {
  std::array<double, 3> r;
  std::array<double, 9> R;
};

Pose pose_of(const Q& q) {
  const Eigen::Matrix4d T = franka_fk(q);
  Pose p;
  for (int i = 0; i < 3; ++i) {
    p.r[i] = T(i, 3);
    for (int j = 0; j < 3; ++j) p.R[3 * i + j] = T(i, j);
  }
  return p;
}

double max_joint_distance(const Q& a, const Q& b) {
  double m = 0;
  for (int j = 0; j < 7; ++j) {
    if (!std::isfinite(a[j]) || !std::isfinite(b[j])) return INFINITY;
    m = std::max(m, std::fabs(std::remainder(a[j] - b[j], 2 * M_PI)));
  }
  return m;
}

double pose_error(const Q& q, const Pose& target) {
  const Eigen::Matrix4d T = franka_fk(q);
  double e = 0;
  for (int i = 0; i < 3; ++i) {
    e = std::max(e, std::fabs(T(i, 3) - target.r[i]));
    for (int j = 0; j < 3; ++j)
      e = std::max(e, std::fabs(T(i, j) - target.R[3 * i + j]));
  }
  return e;
}

void steep_crossing() {
  // An arm whose swivel crosses theta steeply between two sweep samples
  // (q7 = -2.7625...).  Checked against an independent long-double FK.
  const Q source = {0.02163498611666282,  -0.39534397658360249,
                    0.47414311239950918,  -0.41665230985267909,
                    0.48221668991014266,  0.09884070292201147,
                    2.5049129875729066};
  const Q arm = {-2.1596444852559431,     0.043197034158953866,
                 -2.1587293029696539,     -0.24209336558680494,
                 0.00079389156750727904,  0.089407433851728113,
                 -2.7625219123714939};
  const Pose p = pose_of(source);
  require(pose_error(arm, p) < 1e-12, "steep-crossing arm reproduces the pose");
  const double theta = franka_swivel(source);
  std::array<Q, 16> rows;
  const unsigned n = franka_ik_swivel(p.r, p.R, theta, rows);
  double nearest = INFINITY;
  for (unsigned i = 0; i < n; ++i)
    nearest = std::min(nearest, max_joint_distance(rows[i], arm));
  require(nearest < 1e-6, "steep-crossing arm returned by the 16-row solver");
  std::array<Q, 8> near_rows;
  const unsigned n_near =
      franka_ik_swivel_nearest(p.r, p.R, theta, arm, near_rows);
  require(n_near > 0 && max_joint_distance(near_rows[0], arm) < 1e-6,
          "steep-crossing arm first in franka_ik_swivel_nearest");
}

void stale_custom_limits() {
  // Under the Panda preset custom_limits is documented as ignored; an
  // address that cannot be read must not be.
  const Q q = {0.3, -0.5, 0.2, -2.0, 0.4, 1.8, 0.6};
  const Pose p = pose_of(q);
  SolverTuning stale;
  stale.custom_limits =
      reinterpret_cast<const JointLimits*>(std::uintptr_t{8});
  const SwivelPlan plan = franka_plan_swivel(p.r, p.R, stale);
  const SwivelPlan clean = franka_plan_swivel(p.r, p.R);
  std::array<Q, 8> a, b;
  const double theta = franka_swivel(q);
  const unsigned na = franka_ik_swivel(plan, theta, a);
  const unsigned nb = franka_ik_swivel(clean, theta, b);
  bool same = na == nb;
  for (unsigned i = 0; same && i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      same = same && (a[i][j] == b[i][j] ||
                      (std::isnan(a[i][j]) && std::isnan(b[i][j])));
  require(same, "plan with an ignored custom_limits matches a clean plan");
}

void nearest_does_not_allocate() {
  const Q q = {-0.4, 0.3, -0.2, -1.7, 0.5, 2.1, -0.3};
  const Pose p = pose_of(q);
  const SwivelPlan plan = franka_plan_swivel(p.r, p.R);
  std::array<Q, 8> rows;
  // Warm the thread's scratch first.
  for (int k = 0; k < 4; ++k)
    franka_ik_swivel_nearest(p.r, p.R, 0.1 * k, q, rows);
  const std::size_t before = allocations;
  for (int k = 0; k < 64; ++k) {
    franka_ik_swivel_nearest(plan, -3.0 + 0.1 * k, q, rows);
    franka_ik_swivel_nearest(p.r, p.R, -3.0 + 0.1 * k, q, rows);
  }
  require(allocations == before, "warm franka_ik_swivel_nearest allocates");
}

void q6_out_of_reach() {
  // At fixed q6 the shoulder, the elbow and the point P where axis 6 meets
  // the line of axis 7 form a triangle with two fixed sides.  Stretch it
  // straight, then move the target out along it by `excess`: every row
  // returned must still reproduce the target.
  for (const double q6 : {0.02, 0.3, 1.2, 3.0, 3.5}) {
    const double C = 0.088 / std::sin(q6);
    const double A = std::hypot(0.316, 0.0825);
    const double B = std::hypot(0.384 + C, 0.0825);
    const Q q = {0.2, -0.4, 0.3,
                 -std::atan2(0.0825, 0.316) - std::atan2(0.0825, 0.384 + C),
                 0.6, q6, 0.8};
    const Pose p = pose_of(q);
    const Eigen::Vector3d k(p.R[2], p.R[5], p.R[8]);
    const Eigen::Vector3d tip(p.r[0], p.r[1], p.r[2]);
    const Eigen::Vector3d v =
        tip - Eigen::Vector3d(0, 0, 0.333) - (0.2104 + C * std::cos(q6)) * k;
    for (const double excess : {1e-6, 5e-6, 9e-6}) {
      const Eigen::Vector3d dest = tip + ((A + B + excess) - v.norm()) *
                                             v.normalized();
      Pose target = p;
      for (int i = 0; i < 3; ++i) target.r[i] = dest[i];
      std::array<Q, 8> rows, J_rows;
      std::array<std::array<std::array<double, 6>, 7>, 8> J;
      SolverTuning raw;
      raw.limit_preset = LimitPreset::None;
      const unsigned n = franka_ik_q6(target.r, target.R, q6, rows, raw);
      const unsigned nJ = franka_J_ik_q6(target.r, target.R, q6, J, J_rows,
                                         Output::JointsAndJacobian,
                                         Frame::EndEffector, raw);
      bool ok = true;
      for (unsigned i = 0; i < n; ++i)
        ok = ok && pose_error(rows[i], target) < 1e-9;
      for (unsigned i = 0; i < nJ; ++i)
        ok = ok && pose_error(J_rows[i], target) < 1e-9;
      require(ok, "q6 row misses an out-of-reach target");
    }
  }
}

}  // namespace

void* operator new(std::size_t size) {
  ++allocations;
  if (void* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  steep_crossing();
  stale_custom_limits();
  nearest_does_not_allocate();
  q6_out_of_reach();
  if (failures) {
    std::cerr << failures << " failures\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

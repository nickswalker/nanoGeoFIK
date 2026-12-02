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
// 5. An arm with joint 7 at a stop was missed by the swivel solver unless its
//    swivel happened to cross theta between samples.
// 6. Near the joint-5 cone fold (q5 near +-pi/2) arms were missed: the
//    swivel turns back at the cone's edge, and is computed there only to
//    about 1e-13 over the distance to the edge.
// 7. At a type-2 singularity the locked-joint search missed an extremum
//    straddling the end of its turn of q7 samples, so whether a reachable
//    lock was found depended on tuning.q7_sing.
// 8. At a straight elbow the q7 solver's elbow-down test compared l with
//    b1 + b2 exactly, and scalar and batch solves could return 8 rows and 4
//    for one pose, depending on the instruction set.
// 9. A NaN from a degenerate construction passed the trig-domain clamps, and
//    rows of NaN were counted as solutions with limits off.
// 10. A custom joint-7 interval near 1e30 reached the fast sincos through the
//    swivel and q5 searches, which converted an out-of-range double to an
//    integer (UB).  Custom limits beyond 1e9 rad are now rejected.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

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

bool recovered(const Q& source) {
  const Pose p = pose_of(source);
  std::array<Q, 16> rows;
  const unsigned n = franka_ik_swivel(p.r, p.R, franka_swivel(source), rows);
  for (unsigned i = 0; i < n; ++i)
    if (max_joint_distance(rows[i], source) < 1e-6) return true;
  return false;
}

void q7_at_stops() {
  // Portable pseudo-random configurations with joint 7 parked at a stop.
  std::uint64_t state = 0x9e3779b97f4a7c15u;
  auto uniform = [&state] {
    state = state * 6364136223846793005u + 1442695040888963407u;
    return static_cast<double>(state >> 11) * 0x1p-53;
  };
  const JointLimits& L = kPandaJointLimits;
  int misses = 0;
  for (int t = 0; t < 300; ++t) {
    Q q;
    for (int j = 0; j < 7; ++j)
      q[j] = L.lower[j] + (L.upper[j] - L.lower[j]) * uniform();
    for (const double stop : {L.lower[6], L.upper[6]}) {
      q[6] = stop;
      misses += !recovered(q);
    }
  }
  if (misses) std::cerr << misses << " of 600 arms at a q7 stop missed\n";
  require(misses == 0, "arms with joint 7 at a stop returned");
}

void cone_fold() {
  // Arms with q5 = pi/2 - 1e-4 that were missed: near the cone's edge, where
  // the swivel turns back without crossing theta between samples.
  const Q arms[] = {
      {-2.8818395052875529, 0.043257890550105704, 1.3150340857425731,
       -0.31500039119257539, 1.5706963267948966, 1.6053669450547292,
       -0.012814534339608058},
      {0.148301465307244, 0.09615942324129774, -1.6755415342389495,
       -0.47785919887943035, 1.5706963267948966, 0.29244958288650424,
       -0.59616223120498402},
      {-0.98676566475158223, -0.066122525014292624, -0.16303230331054713,
       -0.45208258233108833, 1.5706963267948966, 2.2292252606864684,
       -2.4475240187741933},
  };
  for (const Q& q : arms)
    require(recovered(q), "arm near the cone fold returned");
}

bool finite(const Q& q) {
  for (const double v : q)
    if (!std::isfinite(v)) return false;
  return true;
}

void type2_seam() {
  // Axis 7 through the shoulder.  The arm with this q4 is reachable whatever
  // q7_sing, the q7 at which the search starts its turn.
  const std::array<double, 3> r = {5e-6, 0.0, 0.333 + 0.2104 + 0.6};
  const std::array<double, 9> R = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const double q4 = -1.6083471763103465;
  SolverTuning raw;
  raw.limit_preset = LimitPreset::None;
  for (const double q7_sing :
       {-2.35119449019, -2.34119449019, -1.85119449019, 0.0, 1.5}) {
    raw.q7_sing = q7_sing;
    std::array<Q, 8> rows;
    const unsigned n = franka_ik_q4(r, R, q4, rows, raw);
    bool ok = n > 0;
    for (unsigned i = 0; i < n; ++i)
      ok = ok && finite(rows[i]) && rows[i][3] == q4 &&
           pose_error(rows[i], {r, R}) < 1e-9;
    require(ok, "type-2 lock reached whatever q7_sing");
  }
}

void straight_elbow() {
  // q4 with shoulder, elbow and wrist in line: the two elbows are one arm.
  const double q4 = -std::atan(0.0825 / 0.316) - std::atan(0.0825 / 0.384);
  std::uint64_t state = 12345;
  auto uniform = [&state] {
    state = state * 6364136223846793005u + 1442695040888963407u;
    return static_cast<double>(state >> 11) * 0x1p-53;
  };
  const JointLimits& L = kPandaJointLimits;
  constexpr int N = 200;
  std::vector<std::array<double, 3>> r(N);
  std::vector<std::array<double, 9>> R(N);
  std::vector<double> q7(N);
  for (int i = 0; i < N; ++i) {
    Q q;
    for (int j = 0; j < 7; ++j)
      q[j] = L.lower[j] + (L.upper[j] - L.lower[j]) * uniform();
    q[3] = q4;
    const Pose p = pose_of(q);
    r[i] = p.r;
    R[i] = p.R;
    q7[i] = q[6];
  }
  std::vector<std::array<Q, 8>> batch(N);
  std::vector<unsigned> counts(N);
  franka_ik_q7_batch(N, r.data(), R.data(), q7.data(), batch.data(),
                     counts.data());
  bool same = true, one_elbow = true;
  for (int i = 0; i < N; ++i) {
    std::array<Q, 8> rows;
    const unsigned n = franka_ik_q7(r[i], R[i], q7[i], rows);
    same = same && n == counts[i];
    one_elbow = one_elbow && n <= 4;
  }
  require(same, "scalar and batch q7 counts agree at a straight elbow");
  require(one_elbow, "one elbow at a straight elbow");
}

void no_nan_rows_without_limits() {
  // Joint 6's cone collapses: nothing assembles at this q7.
  const std::array<double, 3> r = {0.2104, 0.088, 0.633};
  const std::array<double, 9> R = {0, 0, 1, 1, 0, 0, 0, 1, 0};
  SolverTuning raw;
  raw.limit_preset = LimitPreset::None;
  std::array<Q, 8> rows;
  bool ok = true;
  for (const double q7 : {M_PI / 4, 0.0, 1.0}) {
    const unsigned n = franka_ik_q7(r, R, q7, rows, raw);
    for (unsigned i = 0; i < n; ++i) ok = ok && finite(rows[i]);
  }
  require(ok, "rows with limits off are finite");
}

void huge_custom_limits() {
  const Q q = {0.2, -0.4, 0.3, -1.9, 0.6, 1.2, 0.8};
  const Pose p = pose_of(q);
  JointLimits limits = kPandaJointLimits;
  limits.lower[6] = 1e30;
  limits.upper[6] = std::nextafter(1e30, INFINITY);
  SolverTuning tuning;
  tuning.limit_preset = LimitPreset::Custom;
  tuning.custom_limits = &limits;
  std::array<Q, 8> rows;
  const unsigned n_swivel =
      franka_ik_swivel(p.r, p.R, franka_swivel(q), rows, tuning);
  const unsigned n_q5 = franka_ik_q5(p.r, p.R, q[4], rows, tuning);
  require(n_swivel == 0 && n_q5 == 0, "custom limits near 1e30 rejected");
  // Within the bound, wide limits still solve.
  limits.lower[6] = -1e3;
  limits.upper[6] = 1e3;
  require(franka_ik_q5(p.r, p.R, q[4], rows, tuning) > 0,
          "wide custom limits still solve");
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
  q7_at_stops();
  cone_fold();
  type2_seam();
  straight_elbow();
  no_nan_rows_without_limits();
  huge_custom_limits();
  if (failures) {
    std::cerr << failures << " failures\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

// franka_ik_q7_batch() and franka_ik_q7_sweep() must return, for every
// sample, what franka_ik_q7() returns: the same count, NaN in the same
// places, and joints equal to round-off.  Covers every limit preset, the
// shoulder singularity, out-of-reach poses, q7 values far outside joint 7's
// range, invalid inputs, and lengths that are not a multiple of the lane
// count.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Pos = std::array<double, 3>;
using Rot = std::array<double, 9>;

constexpr double kJointTol = 1e-9;
constexpr double kPi = 3.14159265358979323846;

int failures = 0;
double worst = 0.0;

void pose(const Q& q, Pos& r, Rot& R) {
  const Eigen::Matrix4d T = franka_fk(q);
  r = {T(0, 3), T(1, 3), T(2, 3)};
  R = {T(0, 0), T(0, 1), T(0, 2), T(1, 0), T(1, 1),
       T(1, 2), T(2, 0), T(2, 1), T(2, 2)};
}

// An angle difference, so that -pi and pi count as equal.
double angle_gap(double a, double b) {
  const double d = std::remainder(a - b, 2.0 * kPi);
  return std::fabs(d);
}

void compare(const char* what, size_t i, const Rows& got, unsigned n_got,
             const Rows& want, unsigned n_want) {
  bool ok = n_got == n_want;
  for (int row = 0; ok && row < 8; ++row)
    for (int j = 0; j < 7; ++j) {
      const double a = got[row][j], b = want[row][j];
      if (std::isnan(a) != std::isnan(b)) {
        ok = false;
        break;
      }
      if (std::isnan(a)) continue;
      // Near the shoulder singularity only q1 + q3 is well determined;
      // each alone carries round-off amplified by 1 / |sin q2|.  Without
      // FMA (x86-64-v2) batch and scalar round differently by a few 1e-14.
      const double tol =
          (j == 0 || j == 2)
              ? kJointTol + 1e-13 / std::fabs(std::sin(want[row][1]))
              : kJointTol;
      const double gap = angle_gap(a, b);
      worst = std::max(worst, gap / tol * kJointTol);
      if (gap > tol) ok = false;
    }
  if (!ok) {
    if (failures < 10) {
      std::cerr << what << " sample " << i << ": " << n_got << " vs " << n_want
                << " rows\n";
      for (int row = 0; row < 8; ++row) {
        for (int j = 0; j < 7; ++j)
          std::cerr << " " << got[row][j] << "/" << want[row][j];
        std::cerr << "\n";
      }
    }
    ++failures;
  }
}

void check_batch(const char* what, const std::vector<Pos>& r,
                 const std::vector<Rot>& R, const std::vector<double>& q7,
                 const SolverTuning& tuning) {
  const size_t n = q7.size();
  std::vector<Rows> rows(n);
  std::vector<unsigned> counts(n, 99);
  franka_ik_q7_batch(n, r.data(), R.data(), q7.data(), rows.data(),
                     counts.data(), tuning);
  for (size_t i = 0; i < n; ++i) {
    Rows want;
    const unsigned n_want = franka_ik_q7(r[i], R[i], q7[i], want, tuning);
    compare(what, i, rows[i], counts[i], want, n_want);
  }
}

void check_sweep(const char* what, const Pos& r, const Rot& R,
                 const std::vector<double>& q7, const SolverTuning& tuning) {
  const size_t n = q7.size();
  std::vector<Rows> rows(n);
  std::vector<unsigned> counts(n, 99);
  franka_ik_q7_sweep(r, R, n, q7.data(), rows.data(), counts.data(), tuning);
  for (size_t i = 0; i < n; ++i) {
    Rows want;
    const unsigned n_want = franka_ik_q7(r, R, q7[i], want, tuning);
    compare(what, i, rows[i], counts[i], want, n_want);
  }
}

}  // namespace

int main() {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const JointLimits& lim = kFr3JointLimits;
  const double nan = std::numeric_limits<double>::quiet_NaN();

  // Custom limits whose midpoints sit off zero, one of them several turns
  // away, so the one-turn wrap does not cover it.
  JointLimits shifted = kPandaJointLimits;
  shifted.lower[0] += 7.0;
  shifted.upper[0] += 7.0;
  shifted.middle[0] += 7.0;
  shifted.middle[3] += 0.3;
  shifted.middle[6] = 0.2;

  SolverTuning tunings[6];
  tunings[0].limit_preset = LimitPreset::None;
  tunings[1].limit_preset = LimitPreset::Panda;
  tunings[2].limit_preset = LimitPreset::FR3;
  tunings[3].limit_preset = LimitPreset::Custom;
  tunings[3].custom_limits = &shifted;
  tunings[4].limit_preset = LimitPreset::Panda;
  tunings[4].check_joint_limits = false;
  tunings[5].limit_preset = LimitPreset::FR3;
  tunings[5].q1_sing = 0.7;
  const char* names[6] = {"None",   "Panda",     "FR3",
                          "Custom", "unchecked", "q1_sing"};

  // Batch: random arms, a third of them with the shoulder singular, every
  // tenth out of reach; q7 the arm's own, random, or far outside the range.
  const size_t n = 4003;
  std::vector<Pos> r(n);
  std::vector<Rot> R(n);
  std::vector<double> q7(n);
  for (size_t i = 0; i < n; ++i) {
    Q q;
    for (int j = 0; j < 7; ++j)
      q[j] = lim.lower[j] + (lim.upper[j] - lim.lower[j]) * unit(rng);
    if (i % 3 == 0) q[1] = 0.0;
    pose(q, r[i], R[i]);
    if (i % 10 == 9) r[i][0] += 1.5;
    switch (i % 4) {
      case 0:
        q7[i] = q[6];
        break;
      case 1:
        q7[i] = -3.5 + 7.0 * unit(rng);
        break;
      case 2:
        q7[i] = q[6] + 1e-3 * (unit(rng) - 0.5);
        break;
      default:
        q7[i] = (unit(rng) < 0.5 ? -1 : 1) * (6.0 + 20.0 * unit(rng));
    }
  }
  // Invalid samples, interleaved with valid ones.
  r[5][1] = nan;
  R[13][4] = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 3; ++k) R[21][3 * k] = -R[21][3 * k];  // a reflection
  q7[34] = nan;
  q7[35] = 1e30;
  for (int t = 0; t < 6; ++t) check_batch(names[t], r, R, q7, tunings[t]);

  // Every length up to two chunks, so the partial final chunk is exercised.
  for (size_t m = 0; m <= 17; ++m) {
    std::vector<Pos> rm(r.begin(), r.begin() + m);
    std::vector<Rot> Rm(R.begin(), R.begin() + m);
    std::vector<double> qm(q7.begin(), q7.begin() + m);
    check_batch("short", rm, Rm, qm, tunings[1]);
  }

  // Sweeps over joint 7's whole range and beyond, for several poses.
  for (int p = 0; p < 40; ++p) {
    Q q;
    for (int j = 0; j < 7; ++j)
      q[j] = lim.lower[j] + (lim.upper[j] - lim.lower[j]) * unit(rng);
    if (p % 4 == 0) q[1] = 0.0;
    Pos rp;
    Rot Rp;
    pose(q, rp, Rp);
    std::vector<double> sweep;
    for (int s = 0; s <= 300; ++s) sweep.push_back(-3.3 + 6.6 * s / 300.0);
    sweep.push_back(q[6]);
    sweep.push_back(40.0);
    sweep.push_back(nan);
    for (int t = 0; t < 6; ++t)
      check_sweep(names[t], rp, Rp, sweep, tunings[t]);
  }
  // A sweep at an invalid pose rejects every sample.
  {
    Pos rp = r[0];
    rp[2] = nan;
    check_sweep("invalid sweep", rp, R[0], {0.1, 0.2, 0.3}, tunings[1]);
  }

  std::cout << "worst joint difference " << worst
            << " rad (scaled near the shoulder singularity)\n";
  if (failures) {
    std::cerr << "FAIL: " << failures << " samples differ\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

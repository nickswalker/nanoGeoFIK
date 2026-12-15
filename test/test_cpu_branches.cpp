// Replay the stop sweep and use q7 as an independent branch check.
#include <cmath>
#include <iostream>
#include <random>

#include "nanogeofik.h"

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;

bool matches(const Q& a, const Q& b, double tolerance) {
  for (int j = 0; j < 7; ++j)
    if (!(std::abs(a[j] - b[j]) < tolerance)) return false;
  return true;
}

int main() {
  for (auto preset : {LimitPreset::Panda, LimitPreset::FR3}) {
    const auto& limits =
        preset == LimitPreset::Panda ? kPandaJointLimits : kFr3JointLimits;
    SolverTuning tuning;
    tuning.limit_preset = preset;
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> unit(0, 1);
    for (int i = 0; i < 110000; ++i) {
      Q q;
      for (int j = 0; j < 7; ++j)
        q[j] =
            limits.lower[j] + unit(rng) * (limits.upper[j] - limits.lower[j]);
      if (i < 100000) q[i % 7] = (i % 2 ? limits.lower : limits.upper)[i % 7];
      // Near the shoulder and cone fold, joint errors are amplified.
      // Allow 10 microradians there while keeping the same pose check.
      else if (i % 2)
        q[1] = 1e-4;
      else
        q[4] = PI / 2 - 1e-4;
      auto t = franka_fk(q);
      std::array<double, 3> r;
      std::array<double, 9> R;
      for (int j = 0; j < 3; ++j) {
        r[j] = t(j, 3);
        for (int k = 0; k < 3; ++k) R[3 * j + k] = t(j, k);
      }
      int lock = 3;
      for (auto solve :
           {franka_ik_q4, franka_ik_q5, franka_ik_q6, franka_ik_q7}) {
        auto fail = [&](const char* why) {
          std::cerr << why << " preset " << int(preset) << " sample " << i
                    << " q" << lock + 1 << "\n";
          return 1;
        };
        Rows rows;
        auto n = solve(r, R, q[lock], rows, tuning);
        if (n > rows.size()) return fail("overflow");
        bool found = false;
        for (unsigned k = 0; k < n; ++k) {
          const Q& a = rows[k];
          bool valid = true;
          for (double x : a) valid &= !std::isnan(x);
          if (!valid) continue;
          for (int j = 0; j < 7; ++j)
            if (!(limits.lower[j] <= a[j] && a[j] <= limits.upper[j]))
              return fail("bounds");
          if (std::abs(a[lock] - q[lock]) > 1e-8 ||
              !((franka_fk(a) - t).cwiseAbs().maxCoeff() < 1e-8))
            return fail("pose or lock");
          found |= matches(a, q, i < 100000 ? 1e-6 : 1e-5);
          if (lock != 6 && i >= 100000) {
            Rows other;
            auto m = franka_ik_q7(r, R, a[6], other, tuning);
            bool reproduced = false;
            for (unsigned l = 0; l < m; ++l)
              reproduced |= matches(a, other[l], 1e-5);
            if (!reproduced) return fail("q7 cross-check");
          }
        }
        if (!found) return fail("source missing");
        ++lock;
      }
    }
  }
}

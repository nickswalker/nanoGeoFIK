// Solvers called from several threads at once, including on unreachable
// poses (the error paths), must agree with serial calls and share no
// mutable state. The disabled logger used to write every error message into
// one shared null std::ostream, a data race. Run under
// `valgrind --tool=helgrind` to check for races (ThreadSanitizer does not see
// this one: the stream internals live in uninstrumented libstdc++); on its
// own this checks only the results.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;

struct Case {
  std::array<double, 3> r;
  std::array<double, 9> R;
  Q q;
};

// Raw bytes of every solver's output for one case.
std::vector<double> solve_all(const Case& c) {
  std::vector<double> out;
  Rows rows;
  auto add = [&](unsigned n) {
    out.push_back(n);
    for (const auto& row : rows) out.insert(out.end(), row.begin(), row.end());
  };
  add(franka_ik_q4(c.r, c.R, c.q[3], rows));
  add(franka_ik_q5(c.r, c.R, c.q[4], rows));
  add(franka_ik_q6(c.r, c.R, c.q[5], rows));
  add(franka_ik_q7(c.r, c.R, c.q[6], rows));
  SolverTuning coarse;
  coarse.n_points = 50;
  add(franka_ik_swivel(c.r, c.R, 0.3, rows, coarse));
  return out;
}

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) return false;
  return true;
}

}  // namespace

int main() {
  std::mt19937_64 rng(10);
  const JointLimits& lim = kPandaJointLimits;
  std::vector<Case> cases;
  for (int i = 0; i < 200; ++i) {
    Case c;
    for (int j = 0; j < 7; ++j)
      c.q[j] = std::uniform_real_distribution<double>(lim.lower[j],
                                                      lim.upper[j])(rng);
    const Eigen::Matrix4d T = franka_fk(c.q);
    c.r = {T(0, 3), T(1, 3), T(2, 3)};
    c.R = {T(0, 0), T(0, 1), T(0, 2), T(1, 0), T(1, 1),
           T(1, 2), T(2, 0), T(2, 1), T(2, 2)};
    // Every other case is out of reach, so the error paths run.
    if (i % 2) c.r[0] += 3.0;
    cases.push_back(c);
  }
  // Out of reach in a way that reaches franka_ik_q7's logging error path.
  cases.push_back({{3, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 1}, Q{}});
  std::vector<std::vector<double>> serial;
  for (const auto& c : cases) serial.push_back(solve_all(c));

  constexpr int kThreads = 8;
  std::vector<int> mismatches(kThreads, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t)
    threads.emplace_back([&, t] {
      for (int pass = 0; pass < 3; ++pass)
        for (size_t i = 0; i < cases.size(); ++i) {
          const size_t k = (i + 37 * t) % cases.size();
          if (!same(solve_all(cases[k]), serial[k])) ++mismatches[t];
        }
    });
  for (auto& thread : threads) thread.join();
  int total = 0;
  for (int m : mismatches) total += m;
  if (total) {
    std::cerr << "FAIL: " << total << " concurrent results differ\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}

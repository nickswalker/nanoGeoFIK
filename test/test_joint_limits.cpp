#include <cassert>
#include <iostream>
#include <thread>

#include "nanogeofik.h"

int main() {
  std::array<double, 7> lower, upper, def_lower, def_upper;
  nanogeofik_get_default_joint_limits(def_lower, def_upper);
  nanogeofik_get_joint_limits(lower, upper);
  assert(lower == def_lower && upper == def_upper);

  std::array<double, 7> tight_lower = def_lower, tight_upper = def_upper;
  for (int j = 0; j < 7; ++j) {
    tight_lower[j] = def_lower[j] * 0.5;
    tight_upper[j] = def_upper[j] * 0.5;
  }
  nanogeofik_set_joint_limits(tight_lower, tight_upper);

  bool subthread_saw_defaults = false;
  std::thread t([&subthread_saw_defaults, &def_lower, &def_upper]() {
    std::array<double, 7> sub_lower, sub_upper;
    nanogeofik_get_joint_limits(sub_lower, sub_upper);
    subthread_saw_defaults = (sub_lower == def_lower && sub_upper == def_upper);
  });
  t.join();
  assert(subthread_saw_defaults);

  nanogeofik_reset_joint_limits();
  nanogeofik_get_joint_limits(lower, upper);
  assert(lower == def_lower && upper == def_upper);

  assert(nanogeofik_get_check_joint_limits() == true);
  nanogeofik_set_check_joint_limits(false);
  assert(nanogeofik_get_check_joint_limits() == false);
  nanogeofik_set_check_joint_limits(true);
  assert(nanogeofik_get_check_joint_limits() == true);

  std::cout << "All joint limit tests passed successfully!\n";
  return 0;
}

## Benchmarks

nanoGeoFIK against the other analytical Franka IK solvers with a C++ entry point, on 5,015 reachable targets (5,000 drawn uniformly within the joint limits, plus near-limit probes), each solver timed separately on one pinned core of an AMD Ryzen Threadripper 9960X (Clang 21, `-O3 -march=native`). nanoGeoFIK and GeoFIK use their $q_7$ solvers.

![Solve-time distribution](solve_time_comparison.svg)

![Returned-solution distribution](solution_count_comparison.svg)

![Numerical accuracy comparison](numerical_accuracy_comparison.svg)

## Comparison vs Original GeoFIK

> [!Tip]
> Speeds depend on your machine's architecture, and the compiler you use. Clang usually produces higher
> performing binaries than GCC (~2x), which was used in the original GeoFIK benchmarks.

Single-thread benchmark measured on an AMD Ryzen Threadripper 9960X (Zen 5; Clang 21, `-O3 -march=native`, AVX-512). Both libraries solve the same 2,000 poses, the forward kinematics of joint configurations drawn uniformly within the Panda limits (the first 200 of them for the swivel solvers), with default tuning. Each process is pinned to one core and the table reports the fastest of 7 interleaved runs:

| Solver / Function | Redundancy Parameter / Description | Upstream GeoFIK | nanoGeoFIK | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| `franka_ik_q4` | $q_4$ joint angle | 3.34 µs | **0.41 µs** | **8.1x** |
| `franka_ik_q5` | $q_5$ joint angle | *(Not supported)* | **0.63 µs** | **New** |
| `franka_ik_q6` | $q_6$ joint angle | 1.96 µs | **0.26 µs** | **7.6x** |
| `franka_ik_q7` | $q_7$ joint angle | 1.93 µs | **0.19 µs** | **10.1x** |
| `franka_ik_swivel` | Swivel angle $\theta$ (500 pts) | 163 µs | **9.3 µs** | **17.4x** |
| `franka_J_ik_q4` | $q_4$ IK + Jacobians | 3.35 µs | **0.44 µs** | **7.6x** |
| `franka_J_ik_q5` | $q_5$ IK + Jacobians | *(Not supported)* | **0.71 µs** | **New** |
| `franka_J_ik_q6` | $q_6$ IK + Jacobians | 1.98 µs | **0.27 µs** | **7.2x** |
| `franka_J_ik_q7` | $q_7$ IK + Jacobians | 1.94 µs | **0.20 µs** | **9.8x** |
| `franka_J_ik_swivel` | Swivel angle + Jacobians | 191 µs | **9.3 µs** | **20.4x** |
| `franka_fk` | Forward Kinematics | 195 ns | **31 ns** | **6.3x** |
| `J_from_q` | Jacobian from joint angles | 224 ns | **34 ns** | **6.7x** |
| `franka_swivel` | Swivel angle from joint angles | 239 ns | **65 ns** | **3.7x** |

nanoGeoFIK also has entry points with no upstream equivalent, measured on the same machine and poses:

| Function | Description | nanoGeoFIK |
| :--- | :--- | :--- |
| `franka_plan_swivel` | Swivel sweep for one pose, reusable across $\theta$ | 7.1 µs |
| `franka_ik_swivel` (plan) | Swivel solve from a plan | 2.5 µs |
| `franka_ik_swivel_nearest` (plan) | Swivel solve from a plan, nearest row to a seed | 2.5 µs |
| `franka_ik_q7_batch` | $q_7$ solve over a batch of poses, per pose | 65 ns |

## Multi-Threaded Scaling

The original implementation is not thread-safe. nanoGeoFIK keeps no global state, so it scales across cores. On the same Threadripper 9960X, `franka_ik_q7` reaches **~129 million solves/sec** on 24 threads, one per core (effective **~7.8 ns / solve**), and **~199 million solves/sec** on all 48 hardware threads (~5.0 ns / solve).

## Accuracy Comparison

nanoGeoFIK includes numerical precision and stability fixes, returning solutions close to machine precision. Mean end-effector error evaluated across random valid poses by comparing forward kinematics against the requested target pose:

| Solver | Upstream Position Error | nanoGeoFIK Position Error | Upstream Orientation Error | nanoGeoFIK Orientation Error |
| :--- | :--- | :--- | :--- | :--- |
| `franka_ik_q4` | $6 \times 10^{-14}$ m | ✓ $3 \times 10^{-16}$ m | $3 \times 10^{-13}$ rad | ✓ $6 \times 10^{-16}$ rad |
| `franka_ik_q5` | *(Not supported)* | ✓ $2 \times 10^{-14}$ m | *(Not supported)* | ✓ $1 \times 10^{-13}$ rad |
| `franka_ik_q6` | $9 \times 10^{-14}$ m | ✓ $9 \times 10^{-15}$ m | $3 \times 10^{-13}$ rad | ✓ $2 \times 10^{-14}$ rad |
| `franka_ik_q7` | $2 \times 10^{-6}$ m | ✓ $2 \times 10^{-16}$ m | $1 \times 10^{-5}$ rad | ✓ $4 \times 10^{-16}$ rad |
| `franka_ik_swivel` | $1 \times 10^{-5}$ m | ✓ $2 \times 10^{-16}$ m | $2 \times 10^{-13}$ rad | ✓ $4 \times 10^{-16}$ rad |

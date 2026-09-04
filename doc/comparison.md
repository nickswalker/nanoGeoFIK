## Benchmarks

![Solve-time distribution](solve_time_comparison.svg)

![Returned-solution distribution](solution_count_comparison.svg)

![Numerical accuracy comparison](numerical_accuracy_comparison.svg)

## Comparison vs Original GeoFIK

> [!Tip]
> Speeds depend on your machine's architecture, and the compiler you use. Clang usually produces higher
> performing binaries than GCC (~2x), which was used in the original GeoFIK benchmarks.

Single-thread benchmark measured on an AMD Zen 5 CPU (all with Clang, `-O3 -march=native` / AVX-512) across $10^6$ random poses:

| Solver / Function | Redundancy Parameter / Description | Upstream GeoFIK | nanoGeoFIK | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| `franka_ik_q4` | $q_4$ joint angle | 2.17 µs | **0.44 µs** | **4.9x** |
| `franka_ik_q5` | $q_5$ joint angle | *(Not supported)* | **0.67 µs** | **New** |
| `franka_ik_q6` | $q_6$ joint angle | 2.09 µs | **0.27 µs** | **7.7x** |
| `franka_ik_q7` | $q_7$ joint angle | 1.27 µs | **0.22 µs** | **5.8x** |
| `franka_ik_swivel` | Swivel angle $\theta$ (500 pts) | 55.7 µs | **9.7 µs** | **5.7x** |
| `franka_J_ik_q4` | $q_4$ IK + Jacobians | 2.31 µs | **0.48 µs** | **4.8x** |
| `franka_J_ik_q5` | $q_5$ IK + Jacobians | *(Not supported)* | **0.76 µs** | **New** |
| `franka_J_ik_q6` | $q_6$ IK + Jacobians | 2.09 µs | **0.29 µs** | **7.2x** |
| `franka_J_ik_q7` | $q_7$ IK + Jacobians | 1.28 µs | **0.23 µs** | **5.6x** |
| `franka_J_ik_swivel` | Swivel angle + Jacobians | 52.5 µs | **9.7 µs** | **5.4x** |
| `franka_fk` | Forward Kinematics | 173 ns | **111 ns** | **1.6x** |
| `J_from_q` | Jacobian from joint angles | 206 ns | **108 ns** | **1.9x** |

## Multi-Threaded Scaling

The original implementation is not thread-safe. With per-thread state isolation, nanoGeoFIK scales linearly across CPU cores. On 24 threads, throughput reaches **~108 million solves/sec** (effective **~0.009 µs / solve**).

## Accuracy Comparison

nanoGeoFIK includes numerical precision and stability fixes, returning solutions close to machine precision. Mean end-effector error evaluated across random valid poses by comparing forward kinematics against the requested target pose:

| Solver | Upstream Position Error | nanoGeoFIK Position Error | Upstream Orientation Error | nanoGeoFIK Orientation Error |
| :--- | :--- | :--- | :--- | :--- |
| `franka_ik_q4` | $6 \times 10^{-14}$ m | ✓ $3 \times 10^{-16}$ m | $3 \times 10^{-13}$ rad | ✓ $6 \times 10^{-16}$ rad |
| `franka_ik_q5` | *(Not supported)* | ✓ $2 \times 10^{-14}$ m | *(Not supported)* | ✓ $1 \times 10^{-13}$ rad |
| `franka_ik_q6` | $9 \times 10^{-14}$ m | ✓ $9 \times 10^{-15}$ m | $3 \times 10^{-13}$ rad | ✓ $2 \times 10^{-14}$ rad |
| `franka_ik_q7` | $2 \times 10^{-6}$ m | ✓ $2 \times 10^{-16}$ m | $1 \times 10^{-5}$ rad | ✓ $4 \times 10^{-16}$ rad |
| `franka_ik_swivel` | $1 \times 10^{-5}$ m | ✓ $2 \times 10^{-16}$ m | $2 \times 10^{-13}$ rad | ✓ $4 \times 10^{-16}$ rad |

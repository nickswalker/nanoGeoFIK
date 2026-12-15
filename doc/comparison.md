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
| `franka_ik_q5` | $q_5$ joint angle | *(Not supported)* | **0.59 µs** | **New** |
| `franka_ik_q6` | $q_6$ joint angle | 1.95 µs | **0.26 µs** | **7.5x** |
| `franka_ik_q7` | $q_7$ joint angle | 1.92 µs | **0.19 µs** | **10.1x** |
| `franka_ik_swivel` | Swivel angle $\theta$ (500 pts) | 163 µs | **9.2 µs** | **17.7x** |
| `franka_J_ik_q4` | $q_4$ IK + Jacobians | 3.34 µs | **0.44 µs** | **7.6x** |
| `franka_J_ik_q5` | $q_5$ IK + Jacobians | *(Not supported)* | **0.67 µs** | **New** |
| `franka_J_ik_q6` | $q_6$ IK + Jacobians | 1.97 µs | **0.28 µs** | **7.1x** |
| `franka_J_ik_q7` | $q_7$ IK + Jacobians | 1.94 µs | **0.20 µs** | **9.7x** |
| `franka_J_ik_swivel` | Swivel angle + Jacobians | 190 µs | **9.2 µs** | **20.7x** |
| `franka_fk` | Forward Kinematics | 195 ns | **31 ns** | **6.3x** |
| `J_from_q` | Jacobian from joint angles | 224 ns | **34 ns** | **6.5x** |
| `franka_swivel` | Swivel angle from joint angles | 240 ns | **65 ns** | **3.7x** |

nanoGeoFIK also has entry points with no upstream equivalent, measured on the same machine and poses:

| Function | Description | nanoGeoFIK |
| :--- | :--- | :--- |
| `franka_plan_swivel` | Swivel sweep for one pose, reusable across $\theta$ | 6.9 µs |
| `franka_ik_swivel` (plan) | Swivel solve from a plan | 2.5 µs |
| `franka_ik_swivel_nearest` (plan) | Swivel solve from a plan, nearest row to a seed | 2.5 µs |
| `franka_ik_q7_batch` | $q_7$ solve over a batch of poses, per pose | 65 ns |

## Multi-Threaded Scaling

The original implementation is not thread-safe. nanoGeoFIK keeps no global state, so it scales across cores. On the same Threadripper 9960X, `franka_ik_q7` reaches **~129 million solves/sec** on 24 threads (effective **~7.7 ns / solve**), and **~203 million solves/sec** on all 48 hardware threads (~4.9 ns / solve).

## Accuracy Comparison

For each solver we sampled the same 10,000 Panda configurations (seed 77) and computed targets with high precision forward kinematics. Position error is the Euclidean distance. Orientation error is $2\arcsin(\lVert R_{out}-R_{target}\rVert_F / \sqrt{8})$.

| Solver | Upstream Position Error | nanoGeoFIK Position Error | Upstream Orientation Error | nanoGeoFIK Orientation Error |
| :--- | :--- | :--- | :--- | :--- |
| `franka_ik_q4` | $1.3 \times 10^{-14}$ m | $2.1 \times 10^{-16}$ m | $1.5 \times 10^{-13}$ rad | $5.1 \times 10^{-16}$ rad |
| `franka_ik_q5` | *(Not supported)* | $1.8 \times 10^{-14}$ m | *(Not supported)* | $9.2 \times 10^{-14}$ rad |
| `franka_ik_q6` | $4.4 \times 10^{-5}$ m | $2.3 \times 10^{-15}$ m | $2.6 \times 10^{-13}$ rad | $4.7 \times 10^{-15}$ rad |
| `franka_ik_q7` | $1.4 \times 10^{-6}$ m | $1.7 \times 10^{-16}$ m | $9.3 \times 10^{-6}$ rad | $3.9 \times 10^{-16}$ rad |
| `franka_ik_swivel` | $1.5 \times 10^{-5}$ m | $1.8 \times 10^{-16}$ m | $5.2 \times 10^{-14}$ rad | $3.9 \times 10^{-16}$ rad |

The upstream position error is high mostly due to a small number of q6 solutions with a parallel wrist that are off by 8-16 cm.

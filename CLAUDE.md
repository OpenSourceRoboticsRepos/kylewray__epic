# CLAUDE.md

## What this is

`epic` is the code for Wray, Ruiken, Grupen, Zilberstein, "Log-Space Harmonic Function Path
Planning", IROS 2016. A harmonic function (solution of Laplace's equation with goals = 1 and
obstacles = 0 as Dirichlet boundaries) is relaxed with Gauss-Seidel (red/black checkerboard) **in
log space**, which avoids the floating-point underflow that makes classic harmonic potentials flat
(and unusable) in large maps. A collision-free path is then obtained by gradient ascent on the
potential. The solver runs on CUDA (GPU) or on the CPU.

## Layout

- `libepic/` - the core library (`libepic.so`, C API with `extern "C"` functions).
  - `src/harmonic/harmonic_gpu.cu`, `harmonic_cpu.cpp` - log-space Gauss-Seidel solvers (2D/3D),
    `harmonic_complete_{gpu,cpu}` run until the max update `delta < epsilon` (checked every
    `numIterationsToStaggerCheck` iterations, and at least `max(m)` iterations).
  - `harmonic_path_cpu.cpp` - bilinear potential, central-difference gradient, path following
    (`harmonic_compute_path_2d_cpu(h, x, y, stepSize, cdPrecision, maxLength, k, path)`).
  - `harmonic_utilities_*` - set cells (goal/obstacle/free) on CPU/GPU; `harmonic_model_gpu.cu`.
  - `harmonic_legacy_*` - non-log-space SOR baseline (float/double/long double) used in the paper's
    precision comparison.
  - `python/epic/` - ctypes wrapper: `Harmonic`, `HarmonicMap` (loads a grayscale PNG:
    0 = obstacle, 255 = goal, other = free; `solve(process='gpu'|'cpu', epsilon=...)`).
  - `tests/maps/maps.py`, `tests/batch/batch.py` - the authors' scripts (OpenCV GUI / paper batch
    experiments), bundled maps (mazes, mines, UMass, Willow Garage, C-space).
  - `lib/libepic.so` - a prebuilt binary is tracked in git (old CUDA arch); rebuilt in Docker.
- ROS 1 catkin package at the root: `src/epic_navigation_node*.cpp` (node that subscribes to an
  `OccupancyGrid`, relaxes the harmonic function continuously, services `add_goals`,
  `remove_goals`, `set_cells`, `compute_path`, ...), `src/epic_nav_core_plugin.cpp`
  (`nav_core::BaseGlobalPlanner` plugin for move_base), `srv/`, `launch/`, `maps/` (maze, umass).

## Build (native)

```
cd libepic && make            # nvcc; override arch via make FLAGS="... -gencode arch=compute_86,code=sm_86"
catkin build epic             # inside a catkin workspace (links libepic/lib/libepic.so)
```

Python wrapper: Python 3 + numpy + OpenCV; uses `time.clock()` so needs Python <= 3.7 or a shim
(`time.clock = time.process_time`).

## Docker (replication)

`Dockerfile` (root): `nvidia/cuda:11.8.0-devel-ubuntu20.04` + ROS Noetic (ros-base, nav_core,
costmap_2d, map_server, ompl). Builds libepic for sm_86 (RTX 3090) + PTX and the catkin package.

```
docker build --progress=plain -t osrr/kylewray__epic:demo .
docker run --rm --gpus all --name osrr_epic osrr/kylewray__epic:demo
docker run --rm --gpus all --name osrr_epic_ros osrr/kylewray__epic:demo /epic/docker/demo/run_ros_demo.bash
```

- `docker/demo/run_demo.py` (default CMD): for each bundled map, GPU solve (+ CPU solve for maps
  <= `EPIC_CPU_MAX_CELLS`), start = free cell farthest (BFS) from the goals, path extraction,
  checks collision-free + reaches goal, prints a timing table and `[demo] RESULT: PASS|FAIL`.
  Env: `EPIC_MAPS`, `EPIC_EPSILON` (default 1e-3), `EPIC_CPU_MAX_CELLS`.
- `docker/demo/run_ros_demo.bash` + `ros_demo_client.py`: roscore on port 11410, map_server
  (`maps/maze.yaml`), `epic_navigation_node`, add a goal, relax, `compute_path`, check the path on
  the occupancy grid, `[ros_demo] RESULT: PASS|FAIL`.
- `docker/patches/0001-harmonic_gpu-remove-divergent-syncthreads.patch` (applied in the image):
  the Gauss-Seidel kernels call `__syncthreads()` inside divergent branches (locked cells
  `continue`); on Volta+ (independent thread scheduling, e.g. RTX 3090) the first kernel launch
  deadlocks with the GPU at 100%. Removing those in-loop barriers fixes it (red/black updates do
  not need them); GPU and CPU then converge in the same number of iterations.
- Python gotcha: `epic/harmonic.py` imports `epic_harmonic` as a top-level module; use that
  instance (`epic.harmonic_map.eh`) for direct `_epic` calls, not `epic.epic_harmonic`, or ctypes
  rejects the struct ("expected LP_EpicHarmonic instance").
- Without a visible GPU (`-e NVIDIA_VISIBLE_DEVICES=void`), `Harmonic.solve` falls back to CPU.

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/kylewray__epic:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/kylewray__epic:demo osrr/kylewray__epic:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).

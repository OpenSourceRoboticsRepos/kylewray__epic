---
venue: IROS
year: 2016
repo: kylewray__epic
url: https://github.com/kylewray/epic
commit: 4fc4e8f
paper: Log-space harmonic function path planning
languages: C++/CUDA, Python
ros: ROS 1 Noetic
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/run_demo.py, docker/demo/run_ros_demo.bash, docker/demo/ros_demo_client.py, docker/patches/0001-harmonic_gpu-remove-divergent-syncthreads.patch
base_image: nvidia/cuda:11.8.0-devel-ubuntu20.04
gpu_required: optional
data: bundled
demo: log-space harmonic function solved on GPU (and CPU on small maps) for 9 bundled maps, gradient-ascent path from the farthest free start, checked collision-free and reaching a goal; optional ROS 1 epic_navigation_node + map_server compute_path demo
run_command: docker build --progress=plain -t osrr/kylewray__epic:demo . && docker run --rm --gpus all --name osrr_epic osrr/kylewray__epic:demo
result: success
result_detail: 9/9 maps (256x256 to 1397x1213) collision-free start-to-goal paths; GPU 0.07-4.1 s (8.7k-182k it), CPU same iterations 59-216x slower (basic 4.3 s, maze_4 31.7 s, umass 13.2 s); ROS node compute_path PASS
fixes: GPU kernels deadlock on sm_86 (__syncthreads in divergent branches) -> patch removing in-loop barriers; rebuild libepic for sm_86 via make FLAGS override (tracked prebuilt .so); time.clock shim for Python 3.8; use the wrapper's top-level epic_harmonic module instance for direct ctypes calls; start cells chosen with 2-cell wall clearance
image_size: 10 GB
build_minutes: 6
work_minutes: 55
date: "2026-12-05"
---

## Summary

`epic` (Wray, Ruiken, Grupen, Zilberstein, IROS 2016) relaxes a harmonic function in log space
with red/black Gauss-Seidel on CUDA (or CPU) and extracts paths by gradient ascent. The
replication builds `libepic` (CUDA 11.8, sm_86) and the ROS 1 Noetic catkin package in one
image. The default demo solves 9 bundled maps on the RTX 3090 (and the CPU solver for maps up
to 200k cells), and on every map extracts a collision-free path from the free cell farthest
from the goal to the goal. The log-space potentials reach -3651 (maze_2), i.e. e^-3651, which
would underflow to 0 in float/double linear space. This is the paper's point. A second script runs
`epic_navigation_node` with `map_server` headless and gets a valid path through the
`compute_path` service. Result: success. One real fix was needed: the CUDA kernels deadlock on
Volta and newer GPUs.

## Repository

- `libepic/`: C/C++/CUDA library (`harmonic_gpu.cu`, `harmonic_cpu.cpp`, path following in
  `harmonic_path_cpu.cpp`, legacy non-log SOR baseline), plus a Python ctypes wrapper
  (`python/epic/`), the authors' scripts `tests/maps/maps.py` (OpenCV GUI) and
  `tests/batch/batch.py`, and many bundled PNG maps. A prebuilt `lib/libepic.so` is tracked.
- Root: ROS 1 catkin package (`epic_navigation_node`, `epic_nav_core_plugin` for move_base,
  srv/, launch/ with rviz, maps/maze and maps/umass).
- No Dockerfile, no tests and no neural networks.

## Steps

1. Read the README, Makefile, CMakeLists, Python wrapper and kernels. Maps are grayscale PNGs:
   0 = obstacle, 150 = free, 255 = goal.
2. Wrote the `Dockerfile`: `nvidia/cuda:11.8.0-devel-ubuntu20.04` + ROS Noetic (ros-base,
   nav_core, costmap_2d, map_server, ompl, catkin-tools), python3-opencv/numpy. libepic is built
   with the upstream Makefile, with `FLAGS` overridden on the command line to add
   `-gencode arch=compute_86,...`. The catkin package then builds against it. First build OK
   (~4 min), and `catkin build epic` succeeded with no warnings.
3. The first demo run hung, with the GPU at 100% for minutes on a 256x256 map. A probe showed
   all `initialize_*_gpu` calls returning 0 and then a hang in the first
   `harmonic_update_and_check_gpu`. Cause: the kernels call `__syncthreads()` inside divergent
   branches (`if (locked) { __syncthreads(); continue; }`, plus a barrier at the end of a loop
   whose trip count differs per thread). This worked on pre-Volta GPUs but deadlocks with
   independent thread scheduling (sm_70+). Fix: `docker/patches/0001-...patch`, applied with
   `git apply` inside the image. It removes the 4 in-loop barriers and keeps the uniform ones in
   the reductions. Red/black updates of one color only read the other color, so the barriers
   were not needed. After the fix, GPU and CPU converge in identical iteration counts (e.g.
   8701 for basic) to the same delta.
4. Python issues: (a) `time.clock()` was removed in Python 3.8, so the demo sets
   `time.clock = time.process_time`. (b) `epic/harmonic.py` imports `epic_harmonic` as a
   top-level module, so `epic.epic_harmonic` is a second copy whose Structure class ctypes
   rejects ("expected LP_EpicHarmonic instance instead of HarmonicMap"). The demo uses
   `epic.harmonic_map.eh`.
5. The first maze runs returned paths of 5-6 points that never reached the goal. The start cell
   chosen (farthest by BFS) was in a corner touching walls. There, the bilinear/central-difference
   gradient (cdPrecision 0.4) samples the -1e6 obstacle cells and oscillates, and the path stops
   with "stuck". Fix in the demo only: start candidates need 2 cells of clearance from
   obstacles. After that, all paths reach the goal.
6. ROS demo: roscore on port 11410, map_server `maps/maze.yaml`, `epic_navigation_node`
   (harmonic, no rviz, 200 steps x 50 Hz), and a rospy client. The client adds a goal at the
   grid centre via `~add_goals`, waits 20 s for the node's continuous GPU relaxation, calls
   `~compute_path`, and checks the path against the OccupancyGrid. It hit the same corner-start
   issue at first and passed after the clearance fix.
7. CPU-only check: this host's default Docker runtime is nvidia, so `-e
   NVIDIA_VISIBLE_DEVICES=void` hides the GPU. The wrapper then prints the GPU allocation
   failure and falls back to the CPU solver, and the demo passes.

## Result

Default run (`docker run --rm --gpus all osrr/kylewray__epic:demo`, epsilon = 1e-3 in log space):

```
[demo] maze_4         free cells informed 100.0%, min log-potential -321.4 (= 2.7e-140 in linear space)
[demo] maze_4         802x242    GPU    0.150s  18401 it | start=(77, 4) bfs=1790 -> path 8037 pts, len 1607.2 px, collision_free=True reached_goal=True | CPU   33.030s  18401 it path_ok=True len 1607.2 (speedup x219.5)
[demo] maze_2         free cells informed 100.0%, min log-potential -3651.4 (= 0 in linear space)
[demo] maze_2         962x962    GPU    4.143s 182201 it | start=(653, 148) bfs=18705 -> path 88357 pts, len 17671.3 px, collision_free=True reached_goal=True | CPU skipped
[demo] summary (epsilon=0.001)
map            size            gpu_s   gpu_it      cpu_s   cpu_it  speedup   bfs_px  path_px   min_logu     ok
basic          256x256         0.073     8701      4.302     8701     58.9      394    298.6      -33.4   True
maze_4         802x242         0.150    18401     33.030    18401    219.5     1790   1607.2     -321.4   True
maze_1         482x482         0.496    49301          -        -        -     4930   4680.0     -969.6   True
umass_lpr      940x310         0.273    32701          -        -        -     1096   1061.4      -65.1   True
umass          218x700         0.132    11601     13.244    11601    100.2      393    365.4      -28.8   True
c_space        474x472         0.222    22801          -        -        -      865    648.2      -40.1   True
maze_2         962x962         4.143   182201          -        -        -    18705  17671.3    -3651.4   True
willow_garage  1397x1213       1.492    50901          -        -        -     1930   1736.0     -140.9   True
mine_1         1280x954        0.484    27001          -        -        -     1003    877.8      -57.0   True
[demo] 9/9 maps: collision-free path from start to goal extracted
[demo] RESULT: PASS
```

(In an earlier run with the CPU limit at 300k cells, maze_1 on the CPU took 116.0 s against
0.59 s on the GPU, about 198x.)

ROS demo:

```
[ros_demo] map 482x482 res 0.10; goal cell (x=242,y=241), start cell (x=445,y=452), BFS distance 3014 cells
[ros_demo] add_goals success=True
[ros_demo] compute_path: 14569 poses in 0.093 s, length 291.36 m (4-connected BFS length 301.40 m), obstacle hits 0, end 0.0 cells from goal
[ros_demo] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kylewray__epic.git
cd kylewray__epic
docker build --progress=plain -t osrr/kylewray__epic:demo .
docker run --rm --gpus all --name osrr_epic osrr/kylewray__epic:demo                 # ~1.5 min
docker run --rm --gpus all --name osrr_epic_ros osrr/kylewray__epic:demo /epic/docker/demo/run_ros_demo.bash
docker run --rm --name osrr_epic_cpu -e NVIDIA_VISIBLE_DEVICES=void -e EPIC_MAPS=basic osrr/kylewray__epic:demo   # CPU fallback
```

Options: `EPIC_MAPS`, `EPIC_EPSILON`, `EPIC_CPU_MAX_CELLS` (default 200000),
`EPIC_START_CLEARANCE`, and for the ROS demo `EPIC_ROS_RELAX`, `EPIC_ROS_MAP`, `ROS_MASTER_PORT`.
Logs: /data/ecervera/replication_scratch/kylewray__epic/{build*.log,demo_gpu.log,demo_ros.log,demo_cpuonly2.log}.

## Limitations / notes

- The upstream kernels do not run on Volta or newer GPUs without the patch: they hang forever.
  The patch only removes barriers. Results match the CPU solver: same iteration counts and the
  same paths to 0.1 px.
- The Python `solve()` wrapper calls `initialize_*_gpu` before `harmonic_complete_gpu`, which
  allocates again. This leaks a little device memory per call. Harmless and left as is.
- Path extraction (`harmonic_compute_path_2d_cpu`) gets stuck when started right next to a wall,
  so the demo picks starts with 2-cell clearance. Timings are wall-clock for the solve only
  (Python map loading excluded). The CPU solver runs only on maps up to 200k cells to keep the
  demo short. The GPU is used by default, and a CPU-only path exists.
- Not run: the paper's legacy-precision comparison (`tests/batch/batch.py`, non-log SOR in
  float/double/long double), the OpenCV GUI scripts, the rviz launch files, and move_base with
  `epic_nav_core_plugin`. The plugin compiles but was not exercised.
- The image is 10 GB (CUDA devel base plus ROS).

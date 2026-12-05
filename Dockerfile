# epic -- Log-space harmonic function path planning (Wray et al., IROS 2016)
# libepic (CUDA + C++ Gauss-Seidel solver in log space) + Python ctypes wrapper + ROS 1 package.
#
# Build (from the repository root):
#   docker build --progress=plain -t osrr/kylewray__epic:demo .
#
# Run the headless GPU/CPU planner demo on the bundled maps (prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --gpus all --name osrr_epic osrr/kylewray__epic:demo
# Options (environment variables, see docker/demo/run_demo.py):
#   -e EPIC_MAPS=maze_4,maze_1,...   maps from libepic/tests/{maps,batch} (or maps/) by stem name
#   -e EPIC_EPSILON=1e-3             convergence threshold (in log space)
#   -e EPIC_CPU_MAX_CELLS=200000     skip the CPU solver on larger maps (it is slow)
# CPU-only (no GPU visible, e.g. -e NVIDIA_VISIBLE_DEVICES=void on hosts whose default runtime is
# nvidia): the wrapper falls back to the CPU solver (the "GPU" column then shows CPU time).
#
# Optional ROS 1 (Noetic) demo: map_server + epic_navigation_node, goals set and a path
# computed through the node's services (headless, unique master port 11410):
#   docker run --rm --gpus all --name osrr_epic_ros osrr/kylewray__epic:demo /epic/docker/demo/run_ros_demo.bash
#
# Notes: a patch (docker/patches/) fixes a GPU-kernel deadlock on sm_70+; the tracked prebuilt libepic/lib/libepic.so is replaced inside the image by a build for
# sm_86 (RTX 3090) + PTX; the Python wrapper uses time.clock() (removed in Python 3.8) which the
# demo script shims with time.process_time.

FROM nvidia/cuda:11.8.0-devel-ubuntu20.04

ARG CUDA_ARCH_FLAGS="-gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86"
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl gnupg2 lsb-release ca-certificates build-essential git \
        python3 python3-numpy python3-opencv \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros1.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-noetic-ros-base ros-noetic-nav-core ros-noetic-costmap-2d ros-noetic-map-server \
        ros-noetic-nav-msgs ros-noetic-geometry-msgs ros-noetic-ompl python3-catkin-tools \
    && rm -rf /var/lib/apt/lists/*

COPY . /catkin_ws/src/epic
RUN ln -s /catkin_ws/src/epic /epic

# libepic: same Makefile, arch flags overridden on the command line. The patch removes the
# __syncthreads() calls inside divergent branches of the Gauss-Seidel kernels, which deadlock
# (GPU spins at 100% forever) on Volta and newer GPUs with independent thread scheduling.
RUN cd /epic && git apply --verbose docker/patches/0001-harmonic_gpu-remove-divergent-syncthreads.patch && \
    cd /epic/libepic && make clean && \
    make FLAGS="-std=c++11 -shared -O3 -use_fast_math -Xcompiler -fPIC -Iinclude ${CUDA_ARCH_FLAGS}" && \
    ls -l lib/libepic.so

# ROS 1 package (navigation node + nav_core plugin), linked against libepic/lib.
RUN . /opt/ros/noetic/setup.sh && cd /catkin_ws && \
    catkin config --extend /opt/ros/noetic -DCMAKE_BUILD_TYPE=Release && \
    catkin build --no-status epic
ENV LD_LIBRARY_PATH=/epic/libepic/lib:${LD_LIBRARY_PATH}

WORKDIR /epic
CMD ["python3", "/epic/docker/demo/run_demo.py"]

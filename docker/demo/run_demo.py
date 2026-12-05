#!/usr/bin/env python3
"""Headless demo for epic (log-space harmonic function path planning, IROS 2016).

For each bundled map (grayscale PNG: 0 = obstacle, 150 = free, 255 = goal):
  1. solve the log-space harmonic function with libepic's GPU Gauss-Seidel solver
     (and the CPU solver for maps up to EPIC_CPU_MAX_CELLS cells),
  2. pick the free cell with the largest BFS (geodesic) distance to the goal set as start,
  3. extract a path by gradient ascent on the potential (harmonic_compute_path_2d_cpu),
  4. check the path ends in a goal cell and never enters an obstacle cell.
Prints per-map timings/iterations and a final "[demo] RESULT: PASS|FAIL" line.
"""

import collections
import ctypes as ct
import os
import sys
import time

import numpy as np

# The upstream wrapper uses time.clock(), removed in Python 3.8.
if not hasattr(time, "clock"):
    time.clock = time.process_time

EPIC = os.environ.get("EPIC_ROOT", "/epic")
sys.path.insert(0, os.path.join(EPIC, "libepic", "python"))
import epic.harmonic_map as _hmm  # noqa: E402
from epic.harmonic_map import HarmonicMap  # noqa: E402
# harmonic_map imports 'epic_harmonic' as a top-level module; use that same instance so the
# ctypes Structure class matches (epic.epic_harmonic would be a second, incompatible copy).
eh = _hmm.eh

SEARCH_DIRS = [os.path.join(EPIC, "libepic", "tests", "maps"),
               os.path.join(EPIC, "libepic", "tests", "batch"),
               os.path.join(EPIC, "maps")]
DEFAULT_MAPS = "basic,maze_4,maze_1,umass_lpr,umass,c_space,maze_2,willow_garage,mine_1"
MAPS = [m for m in os.environ.get("EPIC_MAPS", DEFAULT_MAPS).split(",") if m]
EPSILON = float(os.environ.get("EPIC_EPSILON", "1e-3"))
CPU_MAX_CELLS = int(os.environ.get("EPIC_CPU_MAX_CELLS", "200000"))
STEP, CD_PREC, MAX_LEN = 0.2, 0.4, 1000000   # same as HarmonicMap._compute_streamline
CLEARANCE = int(os.environ.get("EPIC_START_CLEARANCE", "2"))


def find_map(stem):
    for d in SEARCH_DIRS:
        p = os.path.join(d, stem + ".png")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(stem)


def bfs_from_goals(img):
    """4-connected BFS distance (in cells) from the goal set through free/goal cells."""
    h, w = img.shape
    dist = np.full(img.shape, -1, dtype=np.int64)
    q = collections.deque()
    for y, x in zip(*np.nonzero(img == 255)):
        dist[y, x] = 0
        q.append((y, x))
    passable = img != 0
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and passable[ny, nx] and dist[ny, nx] < 0:
                dist[ny, nx] = d
                q.append((ny, nx))
    return dist


def extract_path(hm, x, y):
    k = ct.c_uint(0)
    raw = ct.POINTER(ct.c_float)()
    r = eh._epic.harmonic_compute_path_2d_cpu(hm, float(x), float(y), STEP, CD_PREC, MAX_LEN,
                                              ct.byref(k), ct.byref(raw))
    if r != 0:
        return None
    pts = np.array([(raw[2 * i], raw[2 * i + 1]) for i in range(int(k.value))], dtype=np.float64)
    eh._epic.harmonic_free_path_cpu(ct.byref(raw))
    return pts


def check_path(img, pts):
    h, w = img.shape
    xi = (pts[:, 0] + 0.5).astype(int)   # same cell rounding as libepic
    yi = (pts[:, 1] + 0.5).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    if not inside.all():
        return False, False, 0.0
    collisions = int((img[yi, xi] == 0).sum())
    reached = img[yi[-1], xi[-1]] == 255
    length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    return collisions == 0, bool(reached), length


def run_one(path, process, start=None):
    hm = HarmonicMap()
    hm.load(path)
    img = hm.originalImage
    wall, _ = hm.solve(process=process, epsilon=EPSILON)
    iters = int(hm.currentIteration)
    u = np.ctypeslib.as_array(hm.u, shape=(img.size,)).reshape(img.shape)
    free = img == 150
    # Free cells whose log-potential rose above the obstacle value (-1e6) got "information".
    informed = float((u[free] > -1e6 + 1).mean()) if free.any() else 1.0
    umin = float(u[free & (u > -1e6 + 1)].min()) if free.any() else 0.0
    return hm, img, wall, iters, (informed, umin)


def main():
    os.system("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader "
              "2>/dev/null || echo 'no GPU visible'")
    print("[demo] epsilon=%g maps=%s cpu_max_cells=%d" % (EPSILON, ",".join(MAPS), CPU_MAX_CELLS))
    rows, ok_all = [], True
    for stem in MAPS:
        path = find_map(stem)
        hm, img, wall, iters, informed = run_one(path, "gpu")
        dist = bfs_from_goals(img)
        # Start candidates: reachable free cells with >= CLEARANCE cells to any obstacle (cells
        # touching a wall make the bilinear/central-difference gradient oscillate).
        obst = np.pad(img == 0, CLEARANCE, constant_values=True)
        near = np.zeros(img.shape, dtype=bool)
        for dy in range(2 * CLEARANCE + 1):
            for dx in range(2 * CLEARANCE + 1):
                near |= obst[dy:dy + img.shape[0], dx:dx + img.shape[1]]
        reachable = (img == 150) & (dist > 0) & ~near
        sy, sx = np.unravel_index(np.argmax(np.where(reachable, dist, -1)), img.shape)
        pts = extract_path(hm, sx, sy)
        res = {"map": stem, "size": "%dx%d" % (img.shape[1], img.shape[0]), "cells": img.size,
               "gpu_s": wall, "gpu_it": iters, "informed": informed[0], "umin": informed[1],
               "start": (int(sx), int(sy)), "bfs": int(dist[sy, sx])}
        if pts is None or len(pts) < 2:
            res.update(ok=False, note="path extraction failed")
        else:
            free_ok, reached, length = check_path(img, pts)
            res.update(ok=free_ok and reached, n_pts=len(pts), length=length,
                       collision_free=free_ok, reached=reached, end=tuple(np.round(pts[-1], 1)))
        if img.size <= CPU_MAX_CELLS:
            hm_c, _, cwall, citers, _ = run_one(path, "cpu")
            pts_c = extract_path(hm_c, sx, sy)
            cfree, creached, clen = check_path(img, pts_c) if pts_c is not None else (False, False, 0)
            res.update(cpu_s=cwall, cpu_it=citers, cpu_ok=cfree and creached, cpu_len=clen)
            res["ok"] = res["ok"] and res["cpu_ok"]
        ok_all &= res["ok"]
        rows.append(res)
        print("[demo] %-14s free cells informed %.1f%%, min log-potential %.1f (= %.3g in linear space)"
              % (stem, 100 * res["informed"], res["umin"], np.exp(np.float64(res["umin"]))))
        print("[demo] %-14s %-10s GPU %8.3fs %6d it | start=%s bfs=%d -> path %s pts, len %.1f px, "
              "collision_free=%s reached_goal=%s%s" % (
                  stem, res["size"], wall, iters, res["start"], res["bfs"], res.get("n_pts", "-"),
                  res.get("length", 0.0), res.get("collision_free"), res.get("reached"),
                  (" | CPU %8.3fs %6d it path_ok=%s len %.1f (speedup x%.1f)" %
                   (res["cpu_s"], res["cpu_it"], res["cpu_ok"], res["cpu_len"], res["cpu_s"] / max(wall, 1e-9)))
                  if "cpu_s" in res else " | CPU skipped"), flush=True)

    print("\n[demo] summary (epsilon=%g)" % EPSILON)
    print("%-14s %-10s %10s %8s %10s %8s %8s %8s %8s %10s %6s" % ("map", "size", "gpu_s", "gpu_it", "cpu_s",
          "cpu_it", "speedup", "bfs_px", "path_px", "min_logu", "ok"))
    for r in rows:
        print("%-14s %-10s %10.3f %8d %10s %8s %8s %8d %8.1f %10.1f %6s" % (
            r["map"], r["size"], r["gpu_s"], r["gpu_it"],
            "%.3f" % r["cpu_s"] if "cpu_s" in r else "-", r.get("cpu_it", "-"),
            "%.1f" % (r["cpu_s"] / r["gpu_s"]) if "cpu_s" in r else "-", r["bfs"], r.get("length", 0.0),
            r["umin"], r["ok"]))
    n_ok = sum(r["ok"] for r in rows)
    print("[demo] %d/%d maps: collision-free path from start to goal extracted" % (n_ok, len(rows)))
    print("[demo] RESULT: %s" % ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

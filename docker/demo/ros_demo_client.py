#!/usr/bin/env python3
"""ROS 1 client for the headless epic_navigation_node demo.

Waits for /map, adds a goal through ~add_goals, lets the node relax the harmonic function
(GPU if available) for EPIC_ROS_RELAX seconds, then calls ~compute_path from the free cell
farthest (BFS) from the goal and checks the returned nav_msgs/Path is collision-free on the
occupancy grid and ends at the goal. Prints "[ros_demo] RESULT: PASS|FAIL".
"""
import collections
import os
import sys
import time

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from epic.srv import ModifyGoals, ModifyGoalsRequest, ComputePath, ComputePathRequest

NODE = "/epic_navigation_node"


def bfs(passable, src):
    h, w = passable.shape
    dist = np.full(passable.shape, -1, dtype=np.int64)
    dist[src] = 0
    q = collections.deque([src])
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and passable[ny, nx] and dist[ny, nx] < 0:
                dist[ny, nx] = dist[y, x] + 1
                q.append((ny, nx))
    return dist


def pose(x, y):
    p = PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x, p.pose.position.y = x, y
    p.pose.orientation.w = 1.0
    return p


def main():
    rospy.init_node("epic_demo_client")
    grid = rospy.wait_for_message("/map", OccupancyGrid, timeout=30)
    w, h, res = grid.info.width, grid.info.height, grid.info.resolution
    ox, oy = grid.info.origin.position.x, grid.info.origin.position.y
    data = np.array(grid.data, dtype=np.int16).reshape(h, w)
    passable = data < 50
    passable[0, :] = passable[-1, :] = passable[:, 0] = passable[:, -1] = False
    to_world = lambda gx, gy: (ox + gx * res, oy + gy * res)  # node: cell = round((w - o) / res)

    # Goal: free cell closest to the grid centre; start: reachable free cell farthest from it.
    ys, xs = np.nonzero(passable)
    i = np.argmin((ys - h / 2.0) ** 2 + (xs - w / 2.0) ** 2)
    goal = (int(ys[i]), int(xs[i]))
    dist = bfs(passable, goal)
    # Start: keep >= 2 cells of clearance to obstacles (gradient oscillates right next to walls).
    blocked = np.pad(~passable, 2, constant_values=True)
    near = np.zeros(passable.shape, dtype=bool)
    for dy in range(5):
        for dx in range(5):
            near |= blocked[dy:dy + h, dx:dx + w]
    start = np.unravel_index(np.argmax(np.where(near, -1, dist)), dist.shape)
    print("[ros_demo] map %dx%d res %.2f; goal cell (x=%d,y=%d), start cell (x=%d,y=%d), BFS distance %d cells"
          % (w, h, res, goal[1], goal[0], start[1], start[0], dist[start]), flush=True)

    rospy.wait_for_service(NODE + "/add_goals", timeout=30)
    rospy.wait_for_service(NODE + "/compute_path", timeout=30)
    add_goals = rospy.ServiceProxy(NODE + "/add_goals", ModifyGoals)
    compute_path = rospy.ServiceProxy(NODE + "/compute_path", ComputePath)
    time.sleep(1.0)  # let the node process the occupancy grid
    r = add_goals(ModifyGoalsRequest(goals=[pose(*to_world(goal[1], goal[0]))]))
    print("[ros_demo] add_goals success=%s" % r.success, flush=True)

    relax = float(os.environ.get("EPIC_ROS_RELAX", "20"))
    print("[ros_demo] relaxing harmonic function in the node for %.0f s ..." % relax, flush=True)
    time.sleep(relax)

    req = ComputePathRequest(start=pose(*to_world(start[1], start[0])), step_size=0.2, precision=0.4,
                             max_length=1000000)
    t0 = time.time()
    path = compute_path(req).path
    pts = np.array([(p.pose.position.x, p.pose.position.y) for p in path.poses])
    gx = np.floor((pts[:, 0] - ox) / res + 0.5).astype(int)
    gy = np.floor((pts[:, 1] - oy) / res + 0.5).astype(int)
    inside = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
    collisions = int((data[gy[inside], gx[inside]] >= 50).sum()) + int((~inside).sum())
    end_err = np.hypot(gx[-1] - goal[1], gy[-1] - goal[0])
    length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    print("[ros_demo] compute_path: %d poses in %.3f s, length %.2f m (4-connected BFS length %.2f m), "
          "obstacle hits %d, end %.1f cells from goal" % (len(pts), time.time() - t0, length,
                                                          dist[start] * res / 1.0, collisions, end_err), flush=True)
    ok = len(pts) > 2 and collisions == 0 and end_err <= 1.5
    print("[ros_demo] RESULT: %s" % ("PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

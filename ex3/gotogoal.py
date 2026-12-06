#!/usr/bin/env python3
"""
Task 2.2: closed-loop control of a TurtleBot3 (Waffle Pi) in Gazebo, ROS 2 Humble.

Run (after launching turtlebot3_world.launch.py):
    python3 ros2_gotogoal.py goto 1.0 0.5          # go to point [x, y]
    python3 ros2_gotogoal.py pose 1.0 0.5 1.57     # go to pose [x, y, theta(rad)]
    python3 ros2_gotogoal.py circle 0.5 pursuit    # follow a circle, radius 0.5 m
    python3 ros2_gotogoal.py square 1.0 waypoint   # follow a square, side 1.0 m
    python3 ros2_gotogoal.py                       # just start, type goals online

After the first command the node stays alive and reads new goals from the
terminal ("goal>" prompt), so goals can be changed online. A new goal
replaces the current one. Coordinates are in the odom frame (origin = where
the robot was spawned).

Two path-following solutions are implemented:
  1. waypoint : drive to a list of points one after another (P controller)
  2. pursuit  : pure pursuit on a densified path (smooth, no stopping at corners)
"""
import math
import sys
import threading

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args

HELP = """Commands:
  position               print the robots current pose
  goto X Y               go to point
  pose X Y THETA         go to pose (THETA in radians)
  circle R [mode]        circle of radius R through the current position
  square S [mode]        square with side S starting along current heading
                         mode = waypoint | pursuit (default pursuit)
  stop                   stop the robot
  quit                   exit"""


def wrap(a):
    """Wrap an angle to [-pi, pi]. Without this the robot can turn the long way round."""
    return math.atan2(math.sin(a), math.cos(a))


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def densify(points, spacing=0.05):
    """Insert points so consecutive path points are about `spacing` apart."""
    out = [points[0]]
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / spacing))
        for i in range(1, n + 1):
            t = i / n
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


class GoToGoal(Node):
    def __init__(self):
        super().__init__('go_to_goal')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self.odom_cb,
                                 qos_profile_sensor_data)
        self.create_timer(0.05, self.control_loop)  # 20 Hz

        # Controller parameters (Limits: 0.26 m/s, 1.82 rad/s)
        self.k_lin, self.k_ang = 1.0, 2.0   # Proportional gains
        self.v_max, self.w_max = 0.22, 1.5  # Linear and angular max velocity
        self.tol_final, self.tol_via = 0.05, 0.12  # Distance tolerances. tol_final is for the last target and via is for waypoints [m]
        self.yaw_tol = 0.05                        # Tolerance for the final heading for pose alignment [rad]
        self.v_pursuit, self.lookahead = 0.15, 0.30     # v_purstuit = constant speed for pure pursuit [m/s], and lookahead is how far down the path the robot aims [m]

        self.pose = None            # (x, y, yaw) from odometry
        self.lock = threading.Lock()    # Attributes written by both input thread and main thread are written usin lock, to prevent exceptions
        self.mode = None            # None | 'waypoints' | 'align' | 'pursuit'
        self.targets, self.idx = [], 0  # List of waypoints and the waypoint that is currently being driven to
        self.theta_goal = None  # Target heading
        self.path, self.pidx = [], 0    # Pursuit path and progress index

    # ---------------------------------------------------------------- state
    def odom_cb(self, msg):
        q = msg.pose.pose.orientation   # Orientation is given in quaternions by odometry topic
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),             # Conversion from quaternions to yaw angle (rotation about z axis)
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = msg.pose.pose.position
        self.pose = (p.x, p.y, yaw)

    # ------------------------------------------------------------- commands
    def handle_command(self, tokens):
        """Parse one command (from the command line or the prompt)."""
        try:
            cmd = tokens[0].lower()
            if cmd == 'position':
                x = round(self.pose[0], 2)
                y = round(self.pose[1], 2)
                yaw = round(self.pose[2], 2)
                return f'Current position x:{x} y:{y} yaw{yaw}'
            if cmd == 'goto':
                self.set_waypoints([(float(tokens[1]), float(tokens[2]))])
                return 'Going to point'
            if cmd == 'pose':
                self.set_waypoints([(float(tokens[1]), float(tokens[2]))],
                                   theta=float(tokens[3]))
                return 'Going to pose'
            if cmd in ('circle', 'square'):
                size = float(tokens[1])
                how = tokens[2].lower() if len(tokens) > 2 else 'pursuit'
                pts = self.circle(size) if cmd == 'circle' else self.square(size)
                if how == 'waypoint':
                    self.set_waypoints(pts)
                else:
                    self.set_pursuit(pts)
                return f'Following {cmd} ({how})'
            if cmd == 'stop':
                with self.lock:
                    self.mode = None
                self.pub.publish(Twist())
                return 'Stopped'
            return HELP
        except (ValueError, IndexError):
            return 'Bad arguments.\n' + HELP

    def set_waypoints(self, pts, theta=None):
        with self.lock:
            self.targets, self.idx = pts, 0
            self.theta_goal = theta
            self.mode = 'waypoints'

    def set_pursuit(self, pts):
        with self.lock:
            self.path, self.pidx = densify(pts), 0
            self.mode = 'pursuit'

    # ------------------------------------------------------- path generators
    def circle(self, r, n=24):
        """Counter-clockwise circle of radius r passing through the current pose."""
        x0, y0, th = self.pose
        cx, cy = x0 - r * math.sin(th), y0 + r * math.cos(th)
        phi0 = th - math.pi / 2
        return [(cx + r * math.cos(phi0 + 2 * math.pi * i / n),
                 cy + r * math.sin(phi0 + 2 * math.pi * i / n))
                for i in range(1, n + 1)]

    def square(self, s):
        """Square starting along the current heading, turning left, ending at start."""
        x0, y0, th = self.pose
        ux, uy = math.cos(th), math.sin(th)     # unit vector pointing forward
        vx, vy = -math.sin(th), math.cos(th)    # unit vector pointing left
        p1 = (x0 + s * ux, y0 + s * uy)         # first corner
        p2 = (p1[0] + s * vx, p1[1] + s * vy)   # second  corner
        p3 = (p2[0] - s * ux, p2[1] - s * uy)   # third corner
        return [p1, p2, p3, (x0, y0)]           # fourth corner is the robot starting position

    # --------------------------------------------------------- control loop
    def control_loop(self):
        with self.lock:
            if self.pose is None or self.mode is None:      # Control loop runs only if there is odometry data and an active goal
                return
            cmd = Twist()
            if self.mode == 'waypoints':
                done = self.step_waypoints(cmd)
            elif self.mode == 'align':
                done = self.step_align(cmd)
            else:
                done = self.step_pursuit(cmd)
            if done:
                self.mode = None
                cmd = Twist()  # all zeros = stop
                self.get_logger().info('Goal reached')
            self.pub.publish(cmd)

    def step_waypoints(self, cmd):
        """Proportional controller towards the current waypoint."""
        x, y, yaw = self.pose
        tx, ty = self.targets[self.idx]
        last = self.idx == len(self.targets) - 1
        dist = math.hypot(tx - x, ty - y)           # Computes distance to target

        if dist < (self.tol_final if last else self.tol_via):       # A looser tolerance can be used for intermediate waypoints
            if not last:
                self.idx += 1       # pass through intermediate points without stopping
                return False
            if self.theta_goal is not None:
                self.mode = 'align'  # position reached, now fix the heading
                return False
            return True

        err = wrap(math.atan2(ty - y, tx - x) - yaw)
        # Drive slower when not pointing at the goal; rotate in place if > 90 deg off.
        cmd.linear.x = clip(self.k_lin * dist, 0.0, self.v_max) * max(0.0, math.cos(err))
        cmd.angular.z = clip(self.k_ang * err, -self.w_max, self.w_max)
        return False

    def step_align(self, cmd):
        err = wrap(self.theta_goal - self.pose[2])
        if abs(err) < self.yaw_tol:
            return True
        cmd.angular.z = clip(self.k_ang * err, -self.w_max, self.w_max)
        return False

    def step_pursuit(self, cmd):
        """Pure pursuit: steer towards a point `lookahead` metres ahead on the path."""
        x, y, yaw = self.pose
        path, n = self.path, len(self.path)

        # Closest path point, searched only a short way ahead of the last one
        # (prevents jumping to the start of a closed path such as a circle).
        best, bd = self.pidx, float('inf')
        for i in range(self.pidx, min(self.pidx + 30, n)):
            d = math.hypot(path[i][0] - x, path[i][1] - y)
            if d < bd:
                best, bd = i, d
        self.pidx = best

        d_end = math.hypot(path[-1][0] - x, path[-1][1] - y)
        if best > 0.9 * n and d_end < self.tol_via:
            return True

        j = best
        while j < n - 1 and math.hypot(path[j][0] - x, path[j][1] - y) < self.lookahead:
            j += 1
        tx, ty = path[j]
        ld = max(math.hypot(tx - x, ty - y), 1e-3)
        alpha = wrap(math.atan2(ty - y, tx - x) - yaw)

        if abs(alpha) > math.pi / 2:  # facing away from the path: turn on the spot
            cmd.angular.z = clip(self.k_ang * alpha, -self.w_max, self.w_max)
            return False
        v = min(self.v_pursuit, max(0.05, self.k_lin * d_end))  # slow down at the end
        cmd.linear.x = v
        cmd.angular.z = clip(2.0 * v * math.sin(alpha) / ld, -self.w_max, self.w_max)
        return False

    def stop(self):
        self.pub.publish(Twist())


def input_loop(node):
    print(HELP)
    while rclpy.ok():
        try:
            line = input('goal> ')
        except EOFError:
            break
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0].lower() in ('quit', 'exit'):
            rclpy.shutdown()
            break
        print(node.handle_command(tokens))


def main(args=None):
    rclpy.init(args=args)
    node = GoToGoal()
    try:
        # Wait for the first odometry message so the pose is known.
        while rclpy.ok() and node.pose is None:
            rclpy.spin_once(node, timeout_sec=0.1)

        cli = remove_ros_args(sys.argv)[1:]
        if cli:
            print(node.handle_command(cli))

        threading.Thread(target=input_loop, args=(node,), daemon=True).start()  # Threading allows the input loop to run at the same time as rclpy.spin. 
                                                                                # daemon=True so thread doesn't keep the process alive when main thread finishes
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
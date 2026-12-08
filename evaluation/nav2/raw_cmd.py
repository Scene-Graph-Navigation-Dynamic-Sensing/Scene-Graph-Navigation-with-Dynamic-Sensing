"""Drive the Go2 with a fixed command, bypassing Nav2: raw_cmd.py VX WZ SECONDS
(wall-clock seconds). Used to back the robot off after a collision."""
import math, sys, time, rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
vx, wz, secs = map(float, sys.argv[1:4])
rclpy.init(); n = rclpy.create_node("raw_cmd"); s = []
n.create_subscription(Odometry, "/unitree_go2/odom", lambda m: s.append(m.pose.pose), 10)
pub = n.create_publisher(Twist, "/unitree_go2/cmd_vel", 10)
def yaw(p): q = p.orientation; return math.degrees(math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))
while not s: rclpy.spin_once(n, timeout_sec=0.1)
a = s[-1]; t = time.time()
while time.time() - t < secs:
    m = Twist(); m.linear.x = vx; m.angular.z = wz; pub.publish(m); rclpy.spin_once(n, timeout_sec=0.05)
for _ in range(10): pub.publish(Twist()); rclpy.spin_once(n, timeout_sec=0.05)
b = s[-1]
print(f"from ({a.position.x:.2f},{a.position.y:.2f},{yaw(a):.0f}deg) to ({b.position.x:.2f},{b.position.y:.2f},{yaw(b):.0f}deg) z {b.position.z:.2f}")

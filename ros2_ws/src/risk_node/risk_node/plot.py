import threading
from collections import deque

import matplotlib.pyplot as plt
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, Float64

PERIOD = 0.04       # [s] between redraws, 25 Hz

# Per curve: topic, type, sign that makes > 0 mean too close, label, colour
CURVES = (("/risk/cvar",      Float32,  1.0, "CVaR",         "tab:red"),
          ("/risk/var",       Float32,  1.0, "VaR",          "tab:orange"),
          ("/fer_ssm/margin", Float64, -1.0, "SSM: S_p - d", "tab:blue"))


class RiskPlot(Node):
    """
    The last window_s seconds of the risk curves; above 0 (shaded red) means too close for each of them. Messages
    carry no stamp, so each value is placed at its arrival time on the node clock. The subscriptions only store
    values; `draw` runs in the main thread.

    Topics:
        in:  /risk/cvar, /risk/var      CVaR and VaR of the loss of risk_node [m]
        in:  /fer_ssm/margin            d - S_p of fer_ssm [m], drawn negated
    """

    def __init__(self) -> None:
        super().__init__("risk_plot")
        self.window = self.declare_parameter("window_s", 20.0).value
        self.lock   = threading.Lock()
        self.data   = [deque() for _ in CURVES]
        for i, (topic, msg_type, sign, _, _) in enumerate(CURVES):
            self.create_subscription(msg_type, topic, lambda msg, i=i, sign=sign: self._store(i, sign * msg.data), 10)

        plt.rcParams.update({"font.size": 18, "lines.linewidth": 3.0})
        self.figure, self.axes = plt.subplots(figsize=(12, 6), layout="constrained")
        self.lines = [self.axes.plot([], [], color=colour, label=label)[0] for _, _, _, label, colour in CURVES]
        self.axes.axhspan(0.0, 1e3, color="red", alpha=0.12)
        self.axes.axhline(0.0, color="black", linewidth=1.5)
        self.axes.set_xlim(-self.window, 0.0)
        self.axes.set_xlabel("time from now [s]")
        self.axes.set_ylabel("risk [m]  (> 0: too close)")
        self.axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(CURVES), frameon=False)
        self.axes.grid(True, alpha=0.3)

    def _store(self, i: int, value: float) -> None:
        with self.lock:
            self.data[i].append((self._now(), value))

    def draw(self) -> None:
        """The curves over the last window, the value axis fitted to them and 0."""
        now = self._now()
        with self.lock:
            for points in self.data:
                if points and points[-1][0] > now:      # the clock went back: the bag plays again
                    points.clear()
                while points and points[0][0] < now - self.window:
                    points.popleft()
            curves = [list(points) for points in self.data]

        values = [0.0]
        for line, points in zip(self.lines, curves):
            line.set_data([t - now for t, _ in points], [value for _, value in points])
            values += [value for _, value in points]
        pad = 0.1 * (max(values) - min(values)) + 0.05
        self.axes.set_ylim(min(values) - pad, max(values) + pad)
        self.figure.canvas.draw_idle()

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node    = RiskPlot()
    spinner = threading.Thread(target=spin, args=(node,), daemon=True)
    spinner.start()
    try:
        plt.show(block=False)
        while rclpy.ok() and plt.fignum_exists(node.figure.number):
            node.draw()
            node.figure.canvas.start_event_loop(PERIOD)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        spinner.join()
        node.destroy_node()

# PRD-06: ROS2 Integration

> Module: MANIP-RAAP | Priority: P1  
> Depends on: PRD-03, PRD-05  
> Status: ⬜ Not started

## Objective

Expose RAAP as a ROS2 node that consumes RGB-D observations and task labels, then publishes 2D affordance, 3D contact, and motion proposal messages for downstream manipulation stacks.

## Context (from paper)

The paper’s real-world execution path already defines the semantics needed for a ROS2 interface: image input, contact localization, 3D lift, grasp proposal, and displacement execution.

**Paper reference:** §III-D, §IV-B  
Key phrase: "real-time Cartesian impedance control"

## Acceptance Criteria

- [ ] `src/anima_manip_raap/ros2/node.py` subscribes to RGB-D and task messages, then publishes affordance outputs
- [ ] `ros2/launch/raap.launch.py` starts the node with checkpoint and config parameters
- [ ] bridge code translates ROS messages to the API / pipeline contracts without changing model numerics
- [ ] Test: `uv run pytest tests/test_ros2_bridge.py -v` passes
- [ ] Smoke: launch file starts cleanly in a ROS2 workspace with mocked image input

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_manip_raap/ros2/messages.py` | internal ROS message adapters | §III-D | ~100 |
| `src/anima_manip_raap/ros2/node.py` | ROS2 runtime node | §III-D, §IV-B | ~180 |
| `ros2/launch/raap.launch.py` | launch entrypoint | — | ~80 |
| `tests/test_ros2_bridge.py` | bridge tests | — | ~90 |

## Architecture Detail (from paper)

### Inputs
- `sensor_msgs/Image` RGB
- `sensor_msgs/Image` depth
- `std_msgs/String` task label

### Outputs
- `Affordance2D`: `(u, v, dx, dy)`
- `Affordance3D`: `(x, y, z, tau_x, tau_y, tau_z)`
- optional `PoseStamped` grasp pose

### Algorithm

```python
class RAAPNode(Node):
    def on_frame(self, rgb_msg, depth_msg, task_msg):
        req = ros_messages_to_request(rgb_msg, depth_msg, task_msg)
        pred = self.pipeline.run(**req)
        self.affordance_pub.publish(to_affordance_msg(pred))
```

## Dependencies

```toml
rclpy = "*"
sensor-msgs-py = "*"
cv-bridge = "*"
```

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| API / pipeline package | local | `src/anima_manip_raap/` | produced by PRD-03 / PRD-05 |
| checkpoint | per model | configured in launch params | produced by PRD-02 |

## Test Plan

```bash
uv run pytest tests/test_ros2_bridge.py -v
ros2 launch ros2/launch/raap.launch.py
```

## References

- Paper: §III-D, §IV-B
- Depends on: PRD-03, PRD-05
- Feeds into: PRD-07

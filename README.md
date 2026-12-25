# Robot Programming Assignment

A ROS 2 Humble workspace for a simulated robot navigation, perception, and object inventory assignment. The project combines Gazebo simulation, Nav2 navigation, colour-and-shape detection, and YOLO-based object detection to locate emergency objects in a laboratory environment.

## Features

- Gazebo world and model assets for a rally/lab environment
- Nav2 localization and navigation configuration
- Recorded waypoint tour for complete environment coverage
- Colour-and-shape detection for fire extinguishers and first-aid kits
- Spatial and temporal inventory aggregation for unique object reporting
- YOLO detection support and training results
- Map and occupancy-grid assets

## Repository layout

- `src/world/` - Gazebo world ROS 2 package
- `src/navigation/` - Nav2 launch files, parameters, and waypoint navigation node
- `src/perception/` - detection and inventory aggregation ROS 2 package
- `src/maps/` - occupancy-grid maps
- `src/models/` - Gazebo simulation models
- `src/config/` - SLAM and shared configuration
- `src/rally_obstacle9.world` - main Gazebo world file
- `assets/yolo-training-results/` - YOLO metrics, curves, and trained weights

## Prerequisites

- Ubuntu 22.04
- ROS 2 Humble
- Nav2
- Gazebo simulation packages for the LIMO robot
- Colcon
- Python packages required by the perception nodes

From a ROS 2 workspace, source your environment before building:

```bash
source /opt/ros/humble/setup.bash
```

## Build

Build the relevant packages from the workspace root:

```bash
colcon build --symlink-install --packages-select world navigation perception
source install/setup.bash
```

## Run the simulation

Launch the world package:

```bash
ros2 launch world world.launch.py
```

## Run navigation

Update the map and parameter paths for your workspace, then launch Nav2:

```bash
ros2 launch limo_navigation limo_navigation.launch.py \
  map:=<workspace>/src/maps/my_map_obstacle.yaml \
  params_file:=<workspace>/src/navigation/config/nav2_params.yaml
```

Run the waypoint tour in a separate terminal:

```bash
ros2 run navigation waypoint_nav
```

## Run perception

Start the colour-and-shape detector:

```bash
ros2 run perception detector_basic
```

Start the inventory aggregator in a separate terminal:

```bash
ros2 run perception inventory_aggregator
```

The detector publishes pose information for each frame. The inventory aggregator associates detections by spatial proximity and class votes, reducing repeated observations to one entry per confirmed object.

## Notes

- Generated Colcon directories (`build/`, `install/`, and `log/`) should not be committed.
- Large model assets and training weights should be verified for licensing and storage constraints before redistribution.
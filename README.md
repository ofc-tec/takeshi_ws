# Takeshi ROS 2 Workspace

ROS 2 Jazzy workspace for the Toyota Human Support Robot (HSR), Takeshi.

Repository: https://github.com/ofc-tec/takeshi_ws

This repository contains our custom ROS 2 packages, launch files, and robot behaviors. The original Toyota HSR packages are maintained separately and are not tracked by this repository.

## Requirements

- Ubuntu 24.04
- ROS 2 Jazzy
- Gazebo Sim
- MoveIt 2
- colcon

Install the ROS 2 development tools:

```bash
sudo apt update
sudo apt install \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    ros-jazzy-ros-gz
```

Initialize rosdep if necessary:

```bash
sudo rosdep init
rosdep update
```

## Workspace Structure

The repository is located directly inside `src`:

```text
~/takeshi_ws/
├── src/                        # Git repository root
│   ├── .git/
│   ├── .gitignore
│   ├── README.md
│   │
│   ├── takeshi_bringup/        # Our custom launch files
│   │
│   ├── hsrb_common/            # Toyota packages
│   ├── hsrb_controllers/
│   ├── hsrb_launch/
│   ├── hsrb_moveit/
│   ├── hsrb_simulator/
│   ├── ...
│   └── tmc_*/
│
├── build/
├── install/
└── log/
```

## Installation

### 1. Install ROS 2 Jazzy

Follow the official installation instructions:

https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html

Source ROS 2:

```bash
source /opt/ros/jazzy/setup.bash
```

### 2. Create the workspace

For a new installation:

```bash
mkdir -p ~/takeshi_ws/src
cd ~/takeshi_ws/src
git clone https://github.com/ofc-tec/takeshi_ws.git .
```

**Important:** The command above assumes `src` is empty.

For an existing Toyota HSR workspace, preserve the installed source repositories and initialize Git in `src` instead. Do not overwrite the existing packages.

### 3. Install Toyota HSR packages

Obtain the ROS 2 Jazzy versions of the Toyota HSR repositories from:

https://github.com/hsr-project

Follow Toyota's installation instructions to obtain the required repositories, dependencies, and simulator resources.

The Toyota packages must be available alongside our custom packages inside `~/takeshi_ws/src`.

**The Toyota repositories are intentionally excluded from our Git tracking.**
cd ~/takeshi_ws/src

for repo in \
    hsrb_controllers \
    hsrb_common \
    hsrb_drivers \
    hsrb_launch \
    hsrb_manipulation \
    hsrb_rosnav \
    hsrb_simulator \
    hsrb_moveit \
    hsrb_teleop \
    hsr_common \
    tmc_gazebo \
    tmc_teleop \
    tmc_common \
    tmc_common_msgs \
    tmc_drivers \
    tmc_database \
    tmc_manipulation \
    tmc_manipulation_base \
    tmc_manipulation_planner \
    tmc_point_cloud \
    tmc_realtime_control \
    tmc_voice \
    tmc_navigation
do
    git clone -b jazzy \
        https://github.com/hsr-project/$repo.git || break
done
### 4. Install dependencies

```bash
cd ~/takeshi_ws

source /opt/ros/jazzy/setup.bash

rosdep install \
    --from-paths src \
    --ignore-src \
    -r -y \
    --rosdistro jazzy
```

### 5. Build

```bash
cd ~/takeshi_ws

colcon build --symlink-install
```

Source the workspace:

```bash
source ~/takeshi_ws/install/setup.bash
```

After modifying a custom package, it can be compiled individually:

```bash
cd ~/takeshi_ws

colcon build \
    --packages-select takeshi_bringup \
    --symlink-install
```

## Simulation

### Toyota HSR apartment

Launch the standard Toyota simulation:

```bash
ros2 launch hsrb_gazebo_launch \
    hsrb_apartment_world.launch.py
```

In another terminal:

```bash
source ~/takeshi_ws/install/setup.bash

ros2 launch hsrb_moveit_config \
    hsrb_demo.launch.py \
    use_sim_time:=true
```

This is our initial reference configuration for testing Takeshi's simulation, controllers, and MoveIt 2.

### Run the behavior tree

The `takeshi_tree` package provides a test behavior tree that moves the arm to
`go`, navigates to `living_room`, moves the head to pan `0.0` radians and
tilt `-0.2` radians, then detects a cup and approaches it with MoveIt.

From a workspace build, source the ROS 2 and workspace setup files:

```bash
source /opt/ros/jazzy/setup.bash
source ~/takeshi_ws/install/setup.bash
```

Ensure the known-locations file exists at
`~/.takeshi/rc_2025_known_locations.yaml`. It must contain a `living_room`
entry for navigation to work.

In separate terminals, start the required systems:

1. Start the Toyota HSR simulation:

```bash
source /opt/ros/jazzy/setup.bash
source ~/takeshi_ws/install/setup.bash

ros2 launch hsrb_gazebo_launch \
    hsrb_apartment_world.launch.py
```

2. Start MoveIt 2:

```bash
source /opt/ros/jazzy/setup.bash
source ~/takeshi_ws/install/setup.bash

ros2 launch hsrb_moveit_config \
    hsrb_demo.launch.py \
    use_sim_time:=true
```

3. Build and run the behavior tree:

```bash
cd ~/takeshi_ws

colcon build \
    --packages-select takeshi_tree \
    --symlink-install

source ~/takeshi_ws/install/setup.bash

ros2 run takeshi_tree task_manager
```

The behavior tree runs the arm, navigation, head, detection, and pregrasp
behaviors in sequence.
Watch the terminal output for `MoveIt goal accepted`, `MoveIt result`, and
navigation status messages. The head behavior uses the MoveIt `head` planning
group and targets `head_pan_joint` and `head_tilt_joint`.

### RC2025 World

Start the RC2025 world, Toyota HSR simulation and navigation, MoveIt 2, and
vision from one terminal. The Robotino workspace provides the
`rto_description` package and the known-locations server.

```bash
source ~/robotino_ros2_ws/install/setup.bash
source ~/takeshi_ws/install/setup.bash
ros2 launch takeshi_bringup takeshi_launch.launch.py
```

Once the controllers and action servers are ready, start the behavior tree
from another terminal with the same overlays sourced.

```bash
ros2 run takeshi_tree task_manager --ros-args -p use_sim_time:=true
```

## Development

Our custom packages are tracked in this repository.

Toyota's original repositories remain independent, allowing upstream updates without mixing them with our own development.

Planned components include:

- `takeshi_bringup`: Simulation and robot launch files.
- Move Commander integration.
- Perception and OctoMap integration.
- Behavior trees for manipulation.
- Autonomous service robot tasks.

## License

Custom packages specify their respective licenses. Third-party packages retain their original licenses.

## Real Robot (Toyota HSR-B)

ROS 2 discovery from the Ubuntu 24.04 / Jazzy laptop was demonstrated on December 9, 2026. Full behavior-tree execution on hardware remains to be validated.

### 1. Direct Ethernet connection

On the laptop, connect the Ethernet cable and create the NetworkManager profile once. Replace `enp2s0` with your actual Ethernet interface if necessary.

```bash
sudo nmcli connection add type ethernet ifname enp2s0 \
    con-name "Takeshi Direct" \
    ipv4.method manual ipv4.addresses 169.254.11.200/16 \
    ipv4.never-default yes ipv6.method disabled
```

If the profile exists, skip creation. Activate it:

```bash
sudo nmcli connection up "Takeshi Direct" ifname enp2s0
ip -br addr
cat /sys/class/net/enp2s0/carrier
```

Expected: `169.254.11.200/16` on the laptop and carrier `1`. If carrier is `0`, check the physical connection and robot power. If ABB or Robotino profiles activate automatically, explicitly select Takeshi Direct. Do not delete the other profiles.

### 2. SSH access

From the laptop:

```bash
ssh administrator@hsrb.local
```

If hostname resolution fails, inspect the robot's network addresses from its local console. The supplied DDS profile uses `169.254.11.192` as a peer, but that address did not respond during the initial wired test. The final successful SSH address and interface were not recorded.

On the robot, inspect the existing configuration without changing it:

```bash
ip -br addr
echo "$SSH_CONNECTION"
cat /etc/opt/tmc/robot/ros2_setup.sh
cat /etc/opt/tmc/robot/cyclonedds_profile.xml
```

Wireless was already configured on Takeshi. Verify which interface is actually used and ensure the DDS peer addresses match the network.

### 3. CycloneDDS profile

On the laptop, install CycloneDDS if needed:

```bash
sudo apt install ros-jazzy-rmw-cyclonedds-cpp
```

Save the supplied profile as `~/cyclonedds_profile.xml`:

```xml
<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS xmlns="https://cdds.io/config" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="https://cdds.io/config https://raw.githubusercontent.com/eclipse-cyclonedds/cyclonedds/master/etc/cyclonedds.xsd">
    <Domain id="any">
        <General>
            <Interfaces>
                <NetworkInterface address="169.254.11.200" />
            </Interfaces>
            <AllowMulticast>false</AllowMulticast>
            <MaxMessageSize>65500B</MaxMessageSize>
        </General>
        <Discovery>
            <ParticipantIndex>auto</ParticipantIndex>
            <MaxAutoParticipantIndex>100</MaxAutoParticipantIndex>
            <Peers>
                <Peer address="169.254.11.192"/>
                <Peer address="localhost"/>
            </Peers>
        </Discovery>
    </Domain>
</CycloneDDS>

```

### 4. ROS 2 environment — real robot

In each laptop terminal used for hardware:

```bash
source /opt/ros/jazzy/setup.bash
source ~/takeshi_ws/install/setup.bash

export ROS_DOMAIN_ID=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/cyclonedds_profile.xml

unset ROS_LOCALHOST_ONLY
unset ROS_AUTOMATIC_DISCOVERY_RANGE
unset ROS_STATIC_PEERS

ros2 daemon stop
ros2 topic list --no-daemon
```

These are the environment settings used in the successful discovery session. Verify the robot's domain and actual network addresses if discovery fails. If the configuration file cannot be opened, verify its path. If the configured address does not match an available interface, check the active network profile.

### 5. Hardware validation (pending)

Do not start Gazebo or simulated controllers on the robot's ROS domain. First inspect the existing ROS graph:

```bash
ros2 node list
ros2 topic list
ros2 service list
ros2 action list -t
ros2 topic echo /joint_states --once
```

Verify TF, MoveIt, navigation, perception and real-world known locations. With a clear workspace, supervision and emergency stop accessible, validate individual behaviors before attempting the complete tree.

The intended full-tree command, after these checks, is:

```bash
ros2 run takeshi_tree task_manager --ros-args -p use_sim_time:=false
```

This command is a planned hardware test, not a verified hardware launch recipe.

### Switching back to simulation

Use fresh terminals. Isolate simulation from hardware by disconnecting the robot network or using a separate ROS domain.

```bash
source /opt/ros/jazzy/setup.bash
source ~/takeshi_ws/install/setup.bash
unset CYCLONEDDS_URI
export ROS_DOMAIN_ID=42
ros2 daemon stop
```

Domain 42 is an example, not a Toyota requirement. Use the same simulation domain in all simulation terminals. Follow the existing Simulation section and set `use_sim_time:=true` for simulation consumers, including:

```bash
ros2 run takeshi_tree task_manager --ros-args -p use_sim_time:=true
```

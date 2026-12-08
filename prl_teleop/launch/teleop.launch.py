"""VR teleop of the left arm (WSG-50 side) with the Quest right controller.

Starts, on top of an already running robot (ros2 launch prl_ur5_run real.launch.py / sim.launch.py):
  1. the Quest reader (oculus_description/oculus.launch.py): /oculus_broadcaster/<side>/pose and /joy
  2. the IK safety controller `controller` (IKteleop/controller), loaded inactive
  3. a switch: left_joint_trajectory_controller -> controller (same position command interfaces)
  4. the teleop node (prl_teleop/config/teleop.yaml), once the switch succeeded

Usage:
  ros2 launch prl_teleop teleop.launch.py
  ros2 launch prl_teleop teleop.launch.py launch_oculus:=false teleop_params:=/path/to/teleop.yaml
Back to the trajectory controller (MoveIt) after teleop:
  ros2 control switch_controllers --deactivate controller --activate left_joint_trajectory_controller
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    launch_oculus = LaunchConfiguration("launch_oculus")
    controller_params = LaunchConfiguration("controller_params")
    teleop_params = LaunchConfiguration("teleop_params")
    replaced_controller = LaunchConfiguration("replaced_controller")
    controller_manager = LaunchConfiguration("controller_manager")

    args = [
        DeclareLaunchArgument("launch_oculus", default_value="true",
                              description="Start the Quest reader (false if it already runs)"),
        DeclareLaunchArgument("controller_params",
                              default_value=PathJoinSubstitution(
                                  [FindPackageShare("controller"), "config", "config.yaml"]),
                              description="Parameters of the IK safety controller"),
        DeclareLaunchArgument("teleop_params",
                              default_value=PathJoinSubstitution(
                                  [FindPackageShare("prl_teleop"), "config", "teleop.yaml"]),
                              description="Parameters of the teleop node"),
        DeclareLaunchArgument("replaced_controller", default_value="left_joint_trajectory_controller",
                              description="Controller deactivated to free the arm command interfaces"),
        DeclareLaunchArgument("controller_manager", default_value="/controller_manager",
                              description="Robot controller manager"),
    ]

    oculus = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare("oculus_description"), "launch", "oculus.launch.py"]),
        condition=IfCondition(launch_oculus),
    )

    # Loaded inactive: it would fail to activate while the trajectory controller holds the interfaces.
    spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "controller",
            "--param-file", controller_params,
            "--controller-manager", controller_manager,
            "--inactive",
        ],
        output="screen",
    )

    # One atomic switch, so the arm is never left without an active controller.
    switch = ExecuteProcess(
        cmd=[
            FindExecutable(name="ros2"), "control", "switch_controllers",
            "--deactivate", replaced_controller,
            "--activate", "controller",
            "--strict",
            "-c", controller_manager,
        ],
        output="screen",
    )

    teleop = Node(
        package="prl_teleop",
        executable="teleop_node",
        parameters=[teleop_params],
        output="screen",
    )

    def on_exit(next_action, step):
        def handler(event, context):
            if event.returncode != 0:
                return LogInfo(msg=f"[teleop.launch] {step} failed (exit code {event.returncode}): stopping here")
            return next_action
        return handler

    return LaunchDescription(args + [
        oculus,
        spawner,
        RegisterEventHandler(OnProcessExit(target_action=spawner,
                                           on_exit=on_exit(switch, "loading `controller`"))),
        RegisterEventHandler(OnProcessExit(target_action=switch,
                                           on_exit=on_exit(teleop, "controller switch"))),
    ])

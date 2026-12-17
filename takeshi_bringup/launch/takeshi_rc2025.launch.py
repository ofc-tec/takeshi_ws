#!/usr/bin/env python3

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch.actions import OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, SetLaunchConfiguration
from launch.event_handlers import OnShutdown
from launch_ros.actions import Node


class RC2025Navigation(PythonLaunchDescriptionSource):
    """Apply Gazebo bumper settings after Toyota's limiter defaults."""

    def _get_launch_description(self, location):
        description = super()._get_launch_description(location)
        # Toyota hardcodes both scanner variants and their startup parameters.
        actions = description.entities
        limiters = [a for a in actions if isinstance(a, Node)
                    and a.node_package == 'tmc_safety_velocity_limiter']
        if len(limiters) != 2:
            raise RuntimeError('Check RC2025 limiter overrides against Toyota navigation.py')

        cloud = IfElseSubstitution(
            LaunchConfiguration('use_rear_scan'), 'urg_merged_cloud', 'urg_cloud')
        actions[actions.index(limiters[0])] = Node(
            package='tmc_safety_velocity_limiter',
            executable='safety_velocity_limiter',
            name='safety_velocity_limiter',
            output='screen',
            remappings=[('obstacle_cloud', cloud),
                        ('input_velocity', 'base_velocity'),
                        ('output_velocity', 'command_velocity_autonomy')],
            parameters=[
                os.path.join(get_package_share_directory('hsrb_common_launch'),
                             'config', 'navigation', 'safety_velocity_limiter.yaml'),
                os.path.join(get_package_share_directory('takeshi_bringup'),
                             'config', 'rc2025_bumper.yaml'),
            ],
        )
        actions.remove(limiters[1])
        return description


def _add_walker(context):
    """Keep the shared world unchanged when launching with the walking actor."""
    scene = ET.parse(LaunchConfiguration('world').perform(context))
    config = Path(get_package_share_directory('takeshi_bringup')) / 'config'
    scene.find('world').append(ET.parse(config / 'rc2025_walker.sdf').find('actor'))
    directory = TemporaryDirectory(prefix='takeshi_rc2025_')
    path = Path(directory.name) / 'rc2025.sdf'
    scene.write(path, encoding='utf-8', xml_declaration=True)
    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[
            OpaqueFunction(function=lambda context: directory.cleanup()),
        ])),
        SetLaunchConfiguration("world", str(path)),
    ]


def generate_launch_description():

    # RC2025 world from Festeshi
    world = os.path.join(
        get_package_share_directory('rto_description'),
        'worlds',
        'robotino_gz_rc2025_xarm.sdf'
    )

    # Official Toyota HSR bringup
    gazebo_launch = os.path.join(
        get_package_share_directory('hsrb_gazebo_bringup'),
        'launch',
        'gazebo_bringup.launch.py'
    )

    # Official Toyota navigation
    navigation_launch = os.path.join(
        get_package_share_directory('hsrb_common_launch'),
        'launch',
        'navigation.py'
    )

    # Same empty map as Toyota's empty world  ### DONT REMOVE; THIS IS REQUIRED FOR NAVIGATION TO WORK when no map is available or pOSSIBLE
    #### DONT ERASE; KEEP COMMENTED OR NOT.ACcording to usage
    #empty_map = os.path.join(
    #    get_package_share_directory('tmc_potential_maps'),
    #    'maps',
    #    'white_space',
    #    'map.yaml'
    #)


    default_map = os.path.join(
        get_package_share_directory('takeshi_bringup'),
        'maps',
        'rc2025.yaml'
    )

    # Official Toyota RViz configuration
    rviz_config = os.path.join(
        get_package_share_directory('hsrb_gazebo_launch'),
        'config',
        'display_full_config.rviz'
    )

    return LaunchDescription([

        DeclareLaunchArgument(
            'world',
            default_value=world
        ),
        DeclareLaunchArgument(
            'gazebo_server_only',
            default_value='false',
            description='Run Gazebo without its GUI.'
        ),

        DeclareLaunchArgument(
            'map',
            #default_value=empty_map   ## FOR RESTAURANT DO NOT REMOVE; ONLY COMMENT OUT IF NEEDED. IA  there is more context to this, please dont remove.
            default_value=default_map
        ),

        DeclareLaunchArgument(
            'rviz',
            default_value='true'
        ),

        DeclareLaunchArgument(
            'use_navigation',
            default_value='true'
        ),
        # Use NVIDIA GPU for Gazebo rendering
        SetEnvironmentVariable(
            name='__NV_PRIME_RENDER_OFFLOAD',
            value='1'
        ),

        SetEnvironmentVariable(
            name='__GLX_VENDOR_LIBRARY_NAME',
            value='nvidia'
        ),

        DeclareLaunchArgument(
            'walker', default_value='false',
            description='Add the walking person to RC2025.'
        ),
        OpaqueFunction(function=_add_walker, condition=IfCondition(LaunchConfiguration('walker'))),

        # Gazebo + Takeshi + controllers + sensors
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gazebo_launch),
            launch_arguments={
                'world_file_name': LaunchConfiguration('world'),
                'gazebo_server_only': LaunchConfiguration('gazebo_server_only'),
                'robot_pos_x': '2.443',
                'robot_pos_y': '-0.528',
                'robot_pos_z': '0.0',
                'robot_rpy_Y': '-3.068'
            }.items()
        ),

        SetEnvironmentVariable(
            name='MAP_MERGER_CONFIG',
            value=os.path.join(
                get_package_share_directory('takeshi_bringup'),
                'config', 'map_merger.yaml'
            ),
            condition=IfCondition(LaunchConfiguration('use_navigation'))
        ),

        # Toyota navigation stack
        IncludeLaunchDescription(
            RC2025Navigation(navigation_launch),
            launch_arguments={
                'use_sim_time': 'true',
                'map': LaunchConfiguration('map'),
                'odom_topic': 'odom'
            }.items(),
            condition=IfCondition(
                LaunchConfiguration('use_navigation')
            )
        ),

        # RViz
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(
                LaunchConfiguration('rviz')
            )
        )
    ])

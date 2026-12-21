"""Risk node: /risk/cvar and /risk/var; with use_plot also the live plot of them."""
from typing import List

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def launch_setup(context, *args, **kwargs) -> List[Node]:
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    log_level = LaunchConfiguration('log_level').perform(context)
    params_file = LaunchConfiguration('params_file').perform(context)
    use_plot = LaunchConfiguration('use_plot').perform(context).lower() == 'true'

    nodes = [
        Node(
            package='risk_node',
            executable='risk_node',
            name='risk_node',
            output='both',
            arguments=['--ros-args', '--log-level', log_level],
            parameters=[params_file, {'use_sim_time': use_sim_time}],
        )
    ]
    if use_plot:
        nodes.append(
            Node(
                package='risk_node',
                executable='risk_plot',
                name='risk_plot',
                output='both',
                arguments=['--ros-args', '--log-level', log_level],
                parameters=[params_file, {'use_sim_time': use_sim_time}],
            ))
    return nodes


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        generate_declared_arguments() + [OpaqueFunction(function=launch_setup)])


def generate_declared_arguments() -> List[DeclareLaunchArgument]:
    return [
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='If true, use the simulated clock (bag replay with --clock).'),
        DeclareLaunchArgument(
            'log_level', default_value='info',
            description='Node log level (debug|info|warn|error|fatal).'),
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution(
                [FindPackageShare('risk_node'), 'config', 'risk_node.yaml']),
            description='Monitor settings file, sampled futures and device of risk_node; window of risk_plot.'),
        DeclareLaunchArgument(
            'use_plot', default_value='true',
            description='If true, also start the live plot risk_plot (needs a display).'),
    ]

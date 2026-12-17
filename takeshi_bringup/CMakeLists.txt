cmake_minimum_required(VERSION 3.8)
project(takeshi_bringup)

find_package(ament_cmake REQUIRED)

# Install launch files and configuration
install(
  DIRECTORY launch config maps
  DESTINATION share/${PROJECT_NAME}
)

# Install Python executables
install(
  PROGRAMS
    scripts/cloud_republisher.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
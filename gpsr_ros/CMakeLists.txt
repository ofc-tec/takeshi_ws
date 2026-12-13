cmake_minimum_required(VERSION 3.8)
project(gpsr_ros)

find_package(ament_cmake REQUIRED)

set(GPSR_ROOT "$ENV{HOME}/gpsr_agent" CACHE PATH "Path to the GPSR planner checkout")
if(NOT EXISTS "${GPSR_ROOT}/run_ros_service.py")
  message(FATAL_ERROR "GPSR launcher missing in ${GPSR_ROOT}. Set GPSR_ROOT to the planner checkout.")
endif()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/checkout-path" "${GPSR_ROOT}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/checkout-path" DESTINATION share/${PROJECT_NAME})
install(PROGRAMS "${GPSR_ROOT}/run_ros_service.py" DESTINATION lib/${PROJECT_NAME} RENAME planner)

ament_package()

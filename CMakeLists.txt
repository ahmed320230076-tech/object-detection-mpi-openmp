cmake_minimum_required(VERSION 3.16)
project(parallel_object_detection LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DETECT_WERROR "Treat compiler warnings as errors" OFF)
add_compile_options(-Wall -Wextra)
if(DETECT_WERROR)
  add_compile_options(-Werror)
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs videoio dnn)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(MPI REQUIRED COMPONENTS CXX)

add_library(detection STATIC
  src/detector.cpp
  src/frames.cpp
  src/options.cpp
  src/report.cpp)
target_include_directories(detection PUBLIC src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(detection PUBLIC ${OpenCV_LIBS})

add_library(openmp_worker STATIC src/openmp_worker.cpp)
target_link_libraries(openmp_worker PUBLIC detection OpenMP::OpenMP_CXX)

add_library(exchange STATIC src/exchange.cpp)
target_link_libraries(exchange PUBLIC detection MPI::MPI_CXX)

add_executable(detect_sequential src/sequential.cpp)
target_link_libraries(detect_sequential PRIVATE detection)

add_executable(detect_openmp src/openmp.cpp)
target_link_libraries(detect_openmp PRIVATE openmp_worker)

add_executable(detect_hybrid src/hybrid.cpp)
target_link_libraries(detect_hybrid PRIVATE openmp_worker exchange)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

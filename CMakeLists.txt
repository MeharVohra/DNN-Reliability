# #cmake_minimum_required(VERSION 3.18..3.23)
cmake_minimum_required(VERSION 3.18)

include(CMakePrintHelpers)

#################################################
## COMPILER OPTIONS

if(NOT DEFINED CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug")
endif()

if(CMAKE_BUILD_TYPE STREQUAL "")
    set(CMAKE_BUILD_TYPE "Debug")
endif()

# set(CMAKE_CXX_FLAGS_DEBUG "-O0 -ggdb -g -Wall -fanalyzer -pedantic -Werror -DDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -ggdb -g -Wall -fanalyzer -DDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

set(CMAKE_CXX_EXTRA_FLAGS "-fmax-errors=10 -Wno-write-strings -Wno-sign-compare")

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS_DEBUG})
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS_RELEASE})
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_EXTRA_FLAGS}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

enable_testing()

#################################################
## COMPILATION OPTIONS

option(VERBOSE "Build the simulator in Verbose mode" OFF)

if(VERBOSE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DVERBOSE")
endif()

#################################################
## DEFINE PYTHON PROJECT

if(NOT DEFINED SKBUILD_PROJECT_NAME)
    set(SKBUILD_PROJECT_NAME "pynvdla")
endif()

project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

#################################################
## IMPORT PYTHON

# find_package(Python COMPONENTS Interpreter Development.Module Development.Embed NumPy REQUIRED)
set(PYBIND_DIR "/home/vohra/.local/lib/python3.12/site-packages/pybind11/share/cmake/pybind11/")
find_package(pybind11 CONFIG REQUIRED HINTS ${PYBIND_DIR})

    # find_package(Python COMPONENTS Development.Embed REQUIRED)
# find_package(PythonLibs 3.7 REQUIRED)

# message(STATUS "Python executable: ${Python_EXECUTABLE}")
# message(STATUS "Python incdir:     ${Python_INCLUDE_DIRS}")
# message(STATUS "Python library:    ${Python_LIBRARIES}")


#################################################
## IMPORT YAML-CPP

set(YAML_CPP_LIBRARY_PATH "/usr/lib/x86_64-linux-gnu")
set(YAML_CPP_INCLUDE_DIR "/usr/include")

find_library(YAML_CPP_LIBRARY NAMES yaml-cpp HINTS ${YAML_CPP_LIBRARY_PATH})

if(NOT YAML_CPP_LIBRARY)
    message(FATAL_ERROR "yaml-cpp library not found. Please check if yaml-cpp is installed in the specified path.")
endif()

#################################################
## PYTHON MODULE

# python_add_library(${SKBUILD_PROJECT_NAME} MODULE "" WITH_SOABI)
pybind11_add_module(${SKBUILD_PROJECT_NAME} MODULE "")

# Generic Target Properties
set_target_properties(${SKBUILD_PROJECT_NAME}
    PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${SKBUILD_PROJECT_NAME}"
        LINKER_LANGUAGE CXX
        )

# Target Dependencies
target_include_directories(${SKBUILD_PROJECT_NAME} PUBLIC core-flare tensorlib profiler flare-nvdla ${YAML_CPP_INCLUDE_DIRS})
target_link_libraries(${SKBUILD_PROJECT_NAME} PUBLIC core-flare tensorlib profiler flare-nvdla ${YAML_CPP_LIBRARY})

target_compile_options(${SKBUILD_PROJECT_NAME} PRIVATE -pedantic)

# Installation specification
install(TARGETS ${SKBUILD_PROJECT_NAME} DESTINATION .)


# Logs
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CXX FLAGS: ${CMAKE_CXX_FLAGS}")

#################################################
## Build Tests

option(BUILD_TESTS "Compile C test for the whole library" OFF)

# if(BUILD_TESTS)
#     add_executable(test_pynvdla "tests/test_pynvdla.cpp")
#     target_include_directories(test_pynvdla PRIVATE ${Python_INCLUDE_DIRS})
#     target_link_libraries(test_pynvdla PRIVATE ${Python_LIBRARIES})
# endif()

add_subdirectory(src)
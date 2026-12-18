
###########################################
### FLARE-NVDLA
project(flare-nvdla
    VERSION 0.1
    LANGUAGES CXX)

add_library(flare-nvdla STATIC "")


target_link_libraries(flare-nvdla PUBLIC nvdla-hal nvdla-dataprep nvdla-core profiler core-flare)
target_include_directories(flare-nvdla PUBLIC nvdla-hal nvdla-dataprep core-flare nvdla-core profiler)

###########################################

add_subdirectory(core)
add_subdirectory(dataprep)
add_subdirectory(scheduler)
add_subdirectory(include)
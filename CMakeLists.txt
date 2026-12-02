cmake_minimum_required(VERSION 3.21)
project(hdf5bench LANGUAGES C)

# HDF5 with parallel support (subfiling stacks on the MPIO VFD); the
# HDF5_PREFER_PARALLEL default already requests the parallel-enabled build.
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(MPI REQUIRED)

# compile-time probe: does this HDF5 expose the subfiling VFD?
# H5_HAVE_SUBFILING_VFD is defined in H5pubconf.h when configured with it.
include(CheckSymbolExists)
set(CMAKE_REQUIRED_INCLUDES "${HDF5_INCLUDE_DIRS}")
check_symbol_exists(H5_HAVE_SUBFILING_VFD "hdf5.h" HDF5_HAS_SUBFILING_VFD)

add_executable(hdf5bench hdf5bench.c)
target_link_libraries(hdf5bench PRIVATE MPI::MPI_C ${HDF5_LIBRARIES} m)
target_include_directories(hdf5bench PRIVATE ${HDF5_INCLUDE_DIRS})

if(HDF5_HAS_SUBFILING_VFD)
    message(STATUS "HDF5 subfiling VFD: available (-s enabled)")
else()
    message(STATUS "HDF5 subfiling VFD: NOT available (-s will fail at runtime)")
endif()

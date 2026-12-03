cmake_minimum_required(VERSION 3.21)
project(hdf5bench LANGUAGES C CXX)

# HDF5 with parallel support (subfiling stacks on the MPIO VFD); the
# HDF5_PREFER_PARALLEL default already requests the parallel-enabled build.
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(MPI REQUIRED)

# compile-time probe: does this HDF5 expose the subfiling VFD?
# H5_HAVE_SUBFILING_VFD is a macro in H5pubconf.h (included via hdf5.h);
# check_symbol_exists cannot see macros (it takes the symbol's address),
# so probe with an #ifdef compile test instead.  Mirrors the #ifdef used
# by the source itself, so the two always agree.  hdf5.h pulls in <mpi.h>
# for parallel builds, so MPI's include dirs are needed by the probe too.
include(CheckCSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${HDF5_INCLUDE_DIRS};${MPI_C_INCLUDE_DIRS}")
unset(CMAKE_REQUIRED_LIBRARIES) # compile-only: the macro needs no library
check_c_source_compiles(
    "#include <hdf5.h>
#ifdef H5_HAVE_SUBFILING_VFD
int main(void) { return 0; }
#else
#error \"HDF5 built without the subfiling VFD\"
#endif
" HDF5_HAS_SUBFILING_VFD)
unset(CMAKE_REQUIRED_INCLUDES)

add_executable(hdf5bench hdf5bench.c)
target_link_libraries(hdf5bench PRIVATE MPI::MPI_C ${HDF5_LIBRARIES} m)
target_include_directories(hdf5bench PRIVATE ${HDF5_INCLUDE_DIRS})

if(HDF5_HAS_SUBFILING_VFD)
    message(STATUS "HDF5 subfiling VFD: available (-s enabled)")
else()
    message(STATUS "HDF5 subfiling VFD: NOT available (-s will fail at runtime)")
endif()

# bp5bench: optional, built when an ADIOS2 with the BP5 engine is found
find_package(adios2 QUIET)
if(adios2_FOUND)
    add_executable(bp5bench bp5bench.cpp)
    target_link_libraries(bp5bench PRIVATE MPI::MPI_CXX adios2::adios2)
    message(STATUS "bp5bench: building against ADIOS2 ${adios2_VERSION}")
else()
    message(STATUS "bp5bench: ADIOS2 not found, skipping (hdf5bench only)")
endif()

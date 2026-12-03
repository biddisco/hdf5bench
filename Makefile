CC=h5cc
CXX=mpicxx
# ADIOS2 prefix for the bp5 target (uenv/spack view or store path)
ADIOS2_ROOT ?=

all: hdf5bench

hdf5bench:
	$(CC) -Wall -O3 hdf5bench.c -lm -o hdf5bench

bp5: bp5bench.cpp
	$(CXX) -std=c++17 -O3 -I$(ADIOS2_ROOT)/include bp5bench.cpp \
	    -L$(ADIOS2_ROOT)/lib -ladios2 -o bp5bench

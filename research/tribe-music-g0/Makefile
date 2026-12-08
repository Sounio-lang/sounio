CXX ?= g++
CXXFLAGS ?= -std=c++23 -O2 -Wall -Wextra -pedantic

.PHONY: all check test clean

all: g0_cpp g0_sounio summarize

g0_cpp: g0_twin.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

summarize: summarize.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

g0_sounio: g0_sounio.sio
	SOUNIO_STDLIB_PATH=../../stdlib ../../bin/souc compile $< -o $@

check:
	SOUNIO_STDLIB_PATH=../../stdlib ../../bin/souc check g0_sounio.sio

test: g0_cpp g0_sounio
	./test_protocol.sh

clean:
	@true

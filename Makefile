CC ?= cc
CXX ?= c++
PYTHON ?= python3
WARN = -Wall -Wextra -Wconversion -Wpedantic -Werror -ffp-contract=off -UNDEBUG
OPT = -O2
SAN = -O1 -g -fno-omit-frame-pointer -no-pie -fsanitize=address,undefined
.PHONY: all test check sanitize clean
all: build/c-test build/cpp-test
build build/san:
	mkdir -p $@
build/c-test build/san/c-test: tests/check.c c/dotattention.c c/dotattention.h
	$(CC) -std=c11 $(CPPFLAGS) $(CFLAGS) $(OPT) $(WARN) -Ic tests/check.c c/dotattention.c $(LDFLAGS) -lm -o $@
build/cpp-test build/san/cpp-test: tests/check.cpp cpp/dotattention.hpp
	$(CXX) -std=c++17 $(CPPFLAGS) $(CXXFLAGS) $(OPT) $(WARN) -Icpp tests/check.cpp $(LDFLAGS) -o $@
build/c-test build/cpp-test: | build
build/san/c-test build/san/cpp-test: | build/san
build/san/c-test build/san/cpp-test: OPT = $(SAN)
check: all
	$(PYTHON) -B tests/check.py build/c-test build/cpp-test
sanitize: build/san/c-test build/san/cpp-test
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(PYTHON) -B tests/check.py $^
test: check sanitize
clean:
	rm -rf build

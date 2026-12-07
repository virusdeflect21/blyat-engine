CC ?= cc
CFLAGS ?= -Os -flto
CPPFLAGS ?=
LDFLAGS ?= -flto -Wl,--gc-sections -s

.PHONY: all test clean
all: build/blyat-engine

build/blyat-engine: src/blyat.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -Wall -Wextra -Wpedantic -ffunction-sections -fdata-sections $< $(LDFLAGS) -o $@

test: build/blyat-engine
	python3 -m unittest discover -s tests -v

clean:
	rm -f build/blyat-engine

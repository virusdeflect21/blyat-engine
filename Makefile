CC ?= cc
CFLAGS ?= -Os -flto
CPPFLAGS ?=
LDFLAGS ?= -flto -Wl,--gc-sections -s
WARN = -std=c11 -Wall -Wextra -Wpedantic

.PHONY: all test clean
all: build/blyat-engine

build/blyat-engine: src/blyat.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -ffunction-sections -fdata-sections $< $(LDFLAGS) -o $@

build/quote-test: tests/quote_test.c src/blyat.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(WARN) $< -o $@

test: build/blyat-engine build/quote-test
	python3 -m unittest discover -s tests -v

clean:
	rm -f build/blyat-engine build/quote-test

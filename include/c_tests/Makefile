# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

ifeq ($(origin CC),default)
CC := clang-21
endif
CFLAGS := -std=c11 -Wall -Wextra -Werror -O1 -g
OUT_DIR ?= build
LIB_DIR ?= ../../target/debug

ifeq ($(COV),1)
CFLAGS += -fprofile-instr-generate -fcoverage-mapping
endif

.PHONY: all run abi_layout_test clean

all: $(OUT_DIR)/variadic_abi_test

$(OUT_DIR)/variadic_abi_test: variadic_abi_test.c
	mkdir -p $(OUT_DIR)
	$(CC) $(CFLAGS) variadic_abi_test.c -L$(LIB_DIR) -lc_variadic_abi -Wl,-rpath,$(abspath $(LIB_DIR)) -lm -o $@

$(OUT_DIR)/abi_layout_test: abi_layout_test.c
	mkdir -p $(OUT_DIR)
	$(CC) $(CFLAGS) -I.. abi_layout_test.c -o $@

abi_layout_test: $(OUT_DIR)/abi_layout_test
	$(OUT_DIR)/abi_layout_test --dump

run: $(OUT_DIR)/variadic_abi_test
	$(OUT_DIR)/variadic_abi_test

clean:
	rm -rf $(OUT_DIR)

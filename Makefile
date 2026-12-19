## build the wave sibling against a core checkout at the pin.
##
## Written by Aaron Girard, Center for Wave Phenomena,
## Colorado School of Mines, November 2026.
## Updated December 2026.
##
## Copyright 2026 The gabbro authors
##
## SPDX-License-Identifier: Apache-2.0
## SPDX-FileCopyrightText: 2026 The gabbro authors
## Provenance: original work.

## ADR 0014: the core is the tooling's single home, and this build is
## a consumer of it. CORE points at a checkout of the core repo at
## the pin meta/CORE_PIN names, one line: the tag, a space, and the
## full sha the tag resolves to (ci checks the sha out into
## build-core/ and make core-pin holds the tag to it; locally point
## CORE at your integration checkout). the sibling compiles the
## core's libgb, cli layer, and vendored fft from that checkout, its
## own generated registry (src/cli/tools.c, from the core's codegen
## with --root), the numerics its engines share (src/wave), and its
## tools. the passive sibling's Makefile is the pattern.
##
## usage:
##     make CORE=<core checkout>       build (default CORE=build-core;
##                                     a changed CORE needs make clean
##                                     first, the .d files name the old)
##     make gen                        regenerate the registry
##     make check                      registry current, per the core gate
##     make core-pin                   CORE is at the pin's sha, and the
##                                     pin's tag resolves to it there
##     make test                       build, then run the gates (a
##                                     CORE off the pin is warned about)
##     make core-tools                 build the core's own tools too,
##                                     linked into $(BUILD) for examples
##     make examples                   run every tool.toml example
##     make clean

CC     ?= cc
PYTHON ?= python3
CORE   ?= build-core
WERROR ?=
BUILD  ?= build

## a CORE that is not a core checkout fails here by name, before the
## sed below would print its own errors; make clean needs no core.
ifeq (,$(filter clean,$(MAKECMDGOALS)))
ifeq (,$(wildcard $(CORE)/meta/project.toml))
$(error set CORE=<core checkout>: '$(CORE)' holds no meta/project.toml; check out the core at the pin meta/CORE_PIN names (README.md, Building))
endif
endif

WARN  = -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes
OPT  ?= -O2 -g
CSTD  = -std=c99

## the sibling's own sources are time loops over a grid, and gcc
## vectorizes them at -O3 and not at -O2: the 2-D acoustic loop ran
## 2.4 times faster at order 8 on gcc 13 and wrote the same bytes
## (no flag here relaxes the arithmetic). the core's sources keep
## OPT, the flags the core builds them with.
KERNEL_OPT ?= -O3

ifeq ($(WERROR),1)
WARN += -Werror
endif

CPPFLAGS += -I$(CORE)/src/libgb/include -I$(CORE)/src/libgb \
            -I$(CORE)/third_party -I$(CORE)/src/cli -Isrc/cli -Isrc/wave \
            -D_FILE_OFFSET_BITS=64
CPPFLAGS += -MMD -MP
ifeq ($(shell uname -s),Darwin)
CPPFLAGS += -D_DARWIN_C_SOURCE
else
CPPFLAGS += -D_XOPEN_SOURCE=700
endif

CFLAGS += $(CSTD) $(OPT) $(WARN)
LDLIBS += -lm

## the project name and cli prefix are the core's, read from its one
## file that states them, exactly as the core build reads them.
META        = $(CORE)/meta/project.toml
ifneq (,$(wildcard $(META)))
PROJ_NAME  := $(shell sed -n 's/^name[ 	]*=[ 	]*"\([^"]*\)".*/\1/p'       $(META))
CLI_PREFIX := $(shell sed -n 's/^cli_prefix[ 	]*=[ 	]*"\([^"]*\)".*/\1/p' $(META))
endif
NAME_DEFS   = -DGB_NAME='"$(PROJ_NAME)"' -DGB_CLI_PREFIX='"$(CLI_PREFIX)"'

CORE_SRC = $(CORE)/src/libgb/dict.c  \
           $(CORE)/src/libgb/error.c \
           $(CORE)/src/libgb/file.c  \
           $(CORE)/src/libgb/fmt.c   \
           $(CORE)/src/libgb/hdr.c   \
           $(CORE)/third_party/pocketfft/pocketfft.c \
           $(CORE)/src/cli/gbcli.c   \
           $(CORE)/src/cli/gbexpr.c  \
           $(CORE)/src/cli/gbutil.c

include src/cli/tools.mk

## a tool is every .c in its directory: main.c, the shared core that
## builds its plan, and the cpu backend beside them (the device
## story). src/wave holds what the engines share.
OWN_SRC = src/cli/main.c src/cli/tools.c $(wildcard src/wave/*.c) \
          $(foreach t,$(TOOL_NAMES),$(wildcard tools/$(t)/*.c))

CORE_OBJ = $(CORE_SRC:$(CORE)/%.c=$(BUILD)/core/%.o)
OWN_OBJ  = $(OWN_SRC:%.c=$(BUILD)/%.o)

BIN  = $(BUILD)/$(CLI_PREFIX)wave
LINK = $(TOOL_NAMES:%=$(BUILD)/$(CLI_PREFIX)%)

.PHONY: all gen check core-pin test core-tools examples clean

all: $(BIN) $(LINK)

$(BIN): $(CORE_OBJ) $(OWN_OBJ)
	@mkdir -p $(dir $@)
	$(CC) $(CORE_OBJ) $(OWN_OBJ) $(LDLIBS) -o $@

$(LINK): $(BIN)
	@ln -sf $(CLI_PREFIX)wave $@

$(BUILD)/core/%.o: $(CORE)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(NAME_DEFS) $(CFLAGS) \
	    $(if $(findstring pocketfft,$<),-Wno-conversion) -c $< -o $@

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(NAME_DEFS) $(CFLAGS) $(KERNEL_OPT) -c $< -o $@

## the registry is generated by the core's codegen against this tree
## (ADR 0014: no script copies), and the check is the same gate the
## core runs on itself.
gen:
	@$(PYTHON) -B $(CORE)/scripts/codegen.py --root .

check:
	@$(PYTHON) -B $(CORE)/scripts/codegen.py --root . --check

## the pin, held (the 2026-09-26 review, c04): the file is one line
## of two fields, the tag resolves to the pinned sha in CORE, and CORE
## is checked out at that sha. each failure names what it found.
PIN_FILE ?= meta/CORE_PIN

core-pin:
	@set -- $$(cat $(PIN_FILE)); \
	if [ $$# -ne 2 ] || ! echo "$$2" | grep -Eqx '[0-9a-f]{40}'; then \
	    echo "core-pin: $(PIN_FILE) is one line, the tag and its" \
	         "40-hex sha; it holds: $$*" >&2; exit 1; fi; \
	tag=$$1; sha=$$2; \
	git -C $(CORE) rev-parse --git-dir >/dev/null 2>&1 || \
	    { echo "core-pin: $(CORE) is not a git checkout; check out the" \
	           "core at $$tag ($$sha) and pass CORE=<that checkout>" >&2; \
	      exit 1; }; \
	got=$$(git -C $(CORE) rev-parse -q --verify "refs/tags/$$tag^{commit}") || \
	    { echo "core-pin: $(CORE) has no tag $$tag;" \
	           "$(PIN_FILE) pins it at $$sha" >&2; exit 1; }; \
	head=$$(git -C $(CORE) rev-parse HEAD) || exit 1; \
	if [ "$$got" != "$$sha" ]; then \
	    echo "core-pin: the tag $$tag resolves to $$got, but" \
	         "$(PIN_FILE) pins $$sha" >&2; exit 1; fi; \
	if [ "$$head" != "$$sha" ]; then \
	    echo "core-pin: $(CORE) is at $$head, but $(PIN_FILE) pins" \
	         "$$sha ($$tag)" >&2; exit 1; fi; \
	echo "core-pin: $(CORE) is at $$sha, the commit $$tag names"

## the gates of docs/specs/acoustic2d-v1.md sect. 8, W1 to W8,
## against references computed in numpy inside the test. a CORE off
## the pin is warned about first, not refused: the gates may run
## against an integration checkout, but never silently. the tests
## make their wavelets with the core's own tool, so the core's tools
## are built first.
test: all core-tools
	@$(MAKE) -s core-pin CORE=$(CORE) PIN_FILE=$(PIN_FILE) >/dev/null 2>&1 || \
	    echo "test: warning: $(CORE) is not at the pin $(PIN_FILE) names;" \
	         "the gates run against it anyway (make core-pin says why)" >&2
	@$(PYTHON) -B tests/test_acoustic2d.py --build $(BUILD) --core $(CORE)

## the core's own tools, built in the core checkout and linked here so
## the examples and the tests (which pipe through spike and wavelet)
## find one PATH.
core-tools:
	@$(MAKE) -C $(CORE) tools
	@mkdir -p $(BUILD)
	@for t in $(CORE)/build-make/$(CLI_PREFIX)*; do \
	    ln -sf $$(cd $$(dirname $$t) && pwd)/$$(basename $$t) \
	           $(BUILD)/$$(basename $$t); done

examples: all core-tools
	@$(PYTHON) -B $(CORE)/scripts/test_examples.py --root . --build $(BUILD)

clean:
	rm -rf $(BUILD)

-include $(CORE_OBJ:.o=.d) $(OWN_OBJ:.o=.d)

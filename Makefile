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
##     make GB_WITH_CUDA=1             also compile the .cu backends with
##                                     nvcc (default BUILD=build-cuda);
##                                     CUDA_ARCH= the cubins, CUDA_PTX=
##                                     the PTX (their highest), and
##                                     CUDA_LIBDIR= the runtime's lib
##     make agreement                  the cuda build, then the gates
##                                     with W9, the cpu/gpu agreement gate
##     make WAVE_DOUBLE=1              the cpu backend in double precision
##                                     (default BUILD=build-double), for
##                                     gradient checks; not with the card
##     make double                     that build, then W13 and E12 against
##                                     it, which make test also runs
##     make clean

CC     ?= cc
PYTHON ?= python3
CORE   ?= build-core
WERROR ?=

## a CORE that is not a core checkout fails here by name, before the
## sed below would print its own errors; make clean needs no core.
ifeq (,$(filter clean,$(MAKECMDGOALS)))
ifeq (,$(wildcard $(CORE)/meta/project.toml))
$(error set CORE=<core checkout>: '$(CORE)' holds no meta/project.toml; check out the core at the pin meta/CORE_PIN names (README.md, Building))
endif
endif

## the device story: GB_WITH_CUDA=1 compiles every tool's .cu with
## nvcc, links the cuda runtime, and defines GB_WITH_CUDA for the C
## (which turns --describe's cuda_built true and installs the probe).
## without it the build is exactly the cpu build. the toolchain is the
## 12.x line (core docs/design/cuda-toolchain-pin.md): sm_70 for the
## V100s, sm_75 for the development card, sm_80 for the A100s, and
## beside those cubins the PTX of the highest (CUDA_PTX), which the
## driver compiles at load for a newer card. nvcc's host side is c++,
## so the cuda build needs g++ (or another c++ compiler) beside nvcc.
## NVCCFLAGS= on the command line adds to the flags below, and
## CUDA_LIBDIR names the runtime's directory when it is not
## $(CUDA_HOME)/lib64 (a conda or pixi toolkit has lib).
GB_WITH_CUDA ?=
NVCC         ?= nvcc
CUDA_ARCH    ?= 70 75 80
## the double build (spec sect. 3): the time loops' one type, wave_real,
## in double, for the cpu backend alone; the card's kernels are single.
WAVE_DOUBLE  ?=
ifeq ($(WAVE_DOUBLE)$(GB_WITH_CUDA),11)
$(error WAVE_DOUBLE=1 is the cpu backend's alone: the cuda kernels are single precision; build them apart, with GB_WITH_CUDA=1 and no WAVE_DOUBLE)
endif
ifeq ($(GB_WITH_CUDA),1)
BUILD ?= build-cuda
else ifeq ($(WAVE_DOUBLE),1)
BUILD ?= build-double
else
BUILD ?= build
endif
ifeq ($(WAVE_DOUBLE),1)
CPPFLAGS += -DWAVE_DOUBLE
endif

WARN  = -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes
OPT  ?= -O2 -g
CSTD  = -std=c99

## the sibling's own sources are time loops over a grid, and gcc
## vectorizes them at -O3 and not at -O2: the 2-D acoustic loop ran
## 2.4 times faster at order 8 on gcc 13 and wrote the same bytes
## (no flag here relaxes the arithmetic). -ffp-contract=off says what
## gcc does anyway under -std=c99 and clang does not: no multiply is
## fused with an add, so every compiler does the arithmetic the cuda
## backend is built to (--fmad=false, below), operation for
## operation. the core's sources keep OPT, the flags the core builds
## them with.
KERNEL_OPT ?= -O3 -ffp-contract=off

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

## --fmad=false: nvcc fuses a multiply and an add into one rounding
## unless told not to, and gcc under -std=c99 never does. with it off
## the card does the cpu's arithmetic operation for operation, which
## is what holds the two backends closest (docs/specs/acoustic2d-v1.md
## sect. 10 has the measure of both settings).
ifeq ($(GB_WITH_CUDA),1)
CUDA_HOME   ?= $(shell dirname $$(dirname $$(command -v $(NVCC))))
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
CUDA_PTX    ?= $(shell printf '%s\n' $(CUDA_ARCH) | sort -n | tail -n 1)
CPPFLAGS    += -DGB_WITH_CUDA
NVCC_BASE    = -O2 -g -std=c++14 --fmad=false -Wno-deprecated-gpu-targets \
               $(foreach a,$(CUDA_ARCH),-gencode arch=compute_$(a),code=sm_$(a)) \
               -gencode arch=compute_$(CUDA_PTX),code=compute_$(CUDA_PTX) \
               -Xcompiler -Wall,-Wextra$(if $(findstring 1,$(WERROR)),$(comma)-Werror,)
LDLIBS      += -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcudart -lstdc++
endif
comma = ,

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
## story); under GB_WITH_CUDA, every .cu too. src/wave holds what the
## engines share.
OWN_SRC = src/cli/main.c src/cli/tools.c $(wildcard src/wave/*.c) \
          $(foreach t,$(TOOL_NAMES),$(wildcard tools/$(t)/*.c))
CU_SRC  =
ifeq ($(GB_WITH_CUDA),1)
CU_SRC  = src/cli/cuda_probe.cu \
          $(foreach t,$(TOOL_NAMES),$(wildcard tools/$(t)/*.cu))
endif

CORE_OBJ = $(CORE_SRC:$(CORE)/%.c=$(BUILD)/core/%.o)
OWN_OBJ  = $(OWN_SRC:%.c=$(BUILD)/%.o) $(CU_SRC:%.cu=$(BUILD)/%.o)

BIN  = $(BUILD)/$(CLI_PREFIX)wave
LINK = $(TOOL_NAMES:%=$(BUILD)/$(CLI_PREFIX)%)

.PHONY: all gen check core-pin test double agreement core-tools examples clean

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

## nvcc takes the -I and -D flags and its own dependency switch; the
## host side is c++, so the c99 flags stay off it. the caller's
## NVCCFLAGS come after the Makefile's own, which a command-line
## NVCCFLAGS= would otherwise replace whole.
$(BUILD)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(filter -I% -D%,$(CPPFLAGS)) $(NAME_DEFS) $(NVCC_BASE) \
	    $(NVCCFLAGS) -MMD -c $< -o $@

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

## the gates of docs/specs/acoustic2d-v1.md sect. 8, W1 to W12,
## against references computed in numpy inside the test; W9, the
## cpu/gpu agreement gate, runs when the build carries the cuda
## backend and a card is visible, and says out loud when it skips.
## then the gates of docs/specs/elastic2d-v1.md sect. 8, E1 to E11, of
## which E9 is that tool's agreement gate, skipped as W9 is. a CORE off
## the pin is warned about first, not refused: the gates may run
## against an integration checkout, but never silently. the tests
## make their wavelets with the core's own tool, so the core's tools
## are built first.
test: all core-tools
	@$(MAKE) -s core-pin CORE=$(CORE) PIN_FILE=$(PIN_FILE) >/dev/null 2>&1 || \
	    echo "test: warning: $(CORE) is not at the pin $(PIN_FILE) names;" \
	         "the gates run against it anyway (make core-pin says why)" >&2
	@$(PYTHON) -B tests/test_acoustic2d.py --build $(BUILD) --core $(CORE)
	@$(PYTHON) -B tests/test_elastic2d.py --build $(BUILD) --core $(CORE)
	@$(MAKE) -s CORE=$(CORE) BUILD=$(BUILD) double

## W13 and E12 (acoustic spec sect. 3 and 8): the double build beside the
## single one, BUILD=, and the gates that compare them. the double
## build links the core's tools as the single one does, for the
## wavelets of the tests.
double: all core-tools
	@$(MAKE) CORE=$(CORE) WAVE_DOUBLE=1 GB_WITH_CUDA= BUILD=build-double all
	@$(MAKE) CORE=$(CORE) WAVE_DOUBLE=1 GB_WITH_CUDA= BUILD=build-double core-tools
	@$(PYTHON) -B tests/test_double.py --single $(BUILD) --double build-double \
	    --core $(CORE)

## W9 and E9, the cpu/gpu agreement gates (acoustic spec sect. 10,
## elastic spec sect. 12): the cuda build, then the two suites
## against it, in which a skipped W9 or E9 is a failure.
agreement:
	@$(MAKE) CORE=$(CORE) GB_WITH_CUDA=1 BUILD=build-cuda all
	@$(MAKE) CORE=$(CORE) GB_WITH_CUDA=1 BUILD=build-cuda core-tools
	@$(PYTHON) -B tests/test_acoustic2d.py --build build-cuda --core $(CORE) \
	    --require-cuda
	@$(PYTHON) -B tests/test_elastic2d.py --build build-cuda --core $(CORE) \
	    --require-cuda

## the core's own tools, built in the core checkout and linked here so
## the examples and the tests (which pipe through spike and wavelet)
## find one PATH. the core builds them where the link loop below
## reads them, as its cpu build, whatever BUILD= and GB_WITH_CUDA=
## this make was given: make agreement gives both, and a sub-make
## inherits what the command line set.
core-tools:
	@$(MAKE) -C $(CORE) BUILD=build-make GB_WITH_CUDA= tools
	@mkdir -p $(BUILD)
	@for t in $(CORE)/build-make/$(CLI_PREFIX)*; do \
	    ln -sf $$(cd $$(dirname $$t) && pwd)/$$(basename $$t) \
	           $(BUILD)/$$(basename $$t); done

examples: all core-tools
	@$(PYTHON) -B $(CORE)/scripts/test_examples.py --root . --build $(BUILD)

clean:
	rm -rf $(BUILD)

-include $(CORE_OBJ:.o=.d) $(OWN_OBJ:.o=.d)

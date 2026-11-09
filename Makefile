## the wave sibling's make targets against a core checkout at the pin.
##
## Written by Aaron Girard, Center for Wave Phenomena,
## Colorado School of Mines, November 2026.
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
## CORE at your integration checkout). nothing is built here yet: the
## first tool brings the build, on the passive sibling's Makefile as the
## pattern (the core's libgb, cli layer and codegen from CORE, the
## registry generated with the core's codegen --root).
##
## usage:
##     make core-pin CORE=<core checkout>   CORE is at the pin's sha,
##                                          and the pin's tag resolves
##                                          to it there

CORE     ?= build-core
PIN_FILE  = meta/CORE_PIN

.PHONY: core-pin

## the pin, held (the 2026-09-26 review, c04): the file is one line
## of two fields, the tag resolves to the pinned sha in CORE, and CORE
## is checked out at that sha. each failure names what it found.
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

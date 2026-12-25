# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Top level: the code and its Makefile are in ingot/.

.PHONY: all test cuda clean check-dco check-cla check-headers

all test cuda clean:
	$(MAKE) -C ingot $@

check-dco check-cla check-headers:
	./scripts/$@.sh

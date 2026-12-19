PYTHON ?= python3
.PHONY: all rebuild verify
all: rebuild
rebuild:
	$(PYTHON) ../../experiments/reproduce.py check
	$(PYTHON) scripts/typeset.py
	$(PYTHON) scripts/plots.py
	$(PYTHON) scripts/compile.py
	$(PYTHON) scripts/verify.py --sync-markdown

verify:
	$(PYTHON) scripts/verify.py

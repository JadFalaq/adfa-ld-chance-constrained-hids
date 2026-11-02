PYTHON ?= .venv/bin/python

reproduce:
	$(PYTHON) scripts/run_all.py

smoke:
	$(PYTHON) scripts/run_all.py --smoke --outputs outputs/smoke

final:
	$(PYTHON) scripts/run_all.py --final

.PHONY: reproduce smoke final

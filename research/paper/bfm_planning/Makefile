PYTHON ?= /Users/romil/miniconda3/envs/lerobot/bin/python

.PHONY: all clean

all:
	$(PYTHON) experiment.py
	$(PYTHON) make_figures.py
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out

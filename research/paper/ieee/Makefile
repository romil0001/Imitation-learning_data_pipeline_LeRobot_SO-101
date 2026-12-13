PDF = main.pdf

.PHONY: all figures clean

all: figures $(PDF)

figures:
	cd ../../.. && (command -v python >/dev/null && python -c "import matplotlib" >/dev/null 2>&1 && python research/scripts/make_ieee_figures.py || $(HOME)/miniconda3/envs/lerobot/bin/python research/scripts/make_ieee_figures.py)

$(PDF): main.tex references.bib $(wildcard figures/*) $(wildcard tables/*)
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf

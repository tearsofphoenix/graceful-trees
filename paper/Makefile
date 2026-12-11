PAPER := graceful_trees_constructive_algebra
ARXIV_TAR := $(PAPER)_arxiv.tar.gz

.PHONY: all pdf arxiv clean check

all: pdf

pdf: $(PAPER).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex
	@echo "=== Checking for LaTeX warnings / overfull boxes ==="
	@grep -E "Warning|Overfull|Undefined" $(PAPER).log || echo "Clean build: 0 warnings, 0 overfull hboxes."
	rm -f $(PAPER).aux $(PAPER).log $(PAPER).out

arxiv: $(PAPER).tex
	tar -czf $(ARXIV_TAR) $(PAPER).tex
	@echo "Created arXiv source bundle: paper/$(ARXIV_TAR)"
	@tar -tzvf $(ARXIV_TAR)

check: pdf
	@command -v pdfinfo >/dev/null && pdfinfo $(PAPER).pdf || true

clean:
	rm -f $(PAPER).aux $(PAPER).log $(PAPER).out $(PAPER).toc $(PAPER).fls $(PAPER).fdb_latexmk $(PAPER).synctex.gz $(ARXIV_TAR)

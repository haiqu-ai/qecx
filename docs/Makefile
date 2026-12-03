# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
BUILDDIR      = _build
# The server and port of make host, e.g. make docs PORT=8001.
PYTHON        = python3
PORT          = 8000

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help html clean host docs Makefile

# The site: clean page URLs (dirhtml), and every warning fails the build,
# reported all at once (--keep-going). The output is in $(BUILDDIR)/dirhtml.
html: Makefile
	@$(SPHINXBUILD) -M dirhtml "$(SOURCEDIR)" "$(BUILDDIR)" -W --keep-going $(SPHINXOPTS) $(O)

# Everything the build writes: the build folder (with the notebook execution
# cache), the generated API pages and the copied notebooks.
clean:
	rm -rf "$(BUILDDIR)" api/qecx.*.rst tutorials

# Serve the built site on localhost with Python's built-in server.
host:
	@test -d "$(BUILDDIR)/dirhtml" || { echo "No site in $(BUILDDIR)/dirhtml: run make html first." >&2; exit 1; }
	@echo "Serving the docs at http://localhost:$(PORT)/ (Ctrl+C to stop)"
	@$(PYTHON) -m http.server $(PORT) --bind 127.0.0.1 --directory "$(BUILDDIR)/dirhtml"

# Build the site, then serve it.
docs: html
	@$(MAKE) --no-print-directory host

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

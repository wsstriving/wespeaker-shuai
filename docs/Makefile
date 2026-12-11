# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SPHINXPROJ    = wespeaker
SOURCEDIR     = .
BUILDDIR      = _build
HOST          ?= 127.0.0.1
PORT          ?= 8000

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile api serve preview

api:
	sphinx-apidoc -f --separate --module-first -d 2 -o ./python_api ../wespeaker
	python3 -c "p='./python_api/modules.rst'; s=open(p,'r',encoding='utf-8').read(); s=s.replace('wespeaker\n=========', 'Python API Reference\n====================', 1); open(p,'w',encoding='utf-8').write(s)"

serve: api html
	@echo "Serving WeSpeaker docs at http://$(HOST):$(PORT) (Press Ctrl+C to stop)"
	@python3 -m http.server $(PORT) --bind $(HOST) --directory "$(BUILDDIR)/html"

preview: serve

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

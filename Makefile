PYTHON ?= python
# Commit this branch forked from (aeon-toolkit/aeon main), used to fetch the
# unmodified `_weasel_v2.py` for comparison. Update if the branch is rebased.
ORIGINAL_COMMIT ?= 6c9cc07440f4bdf2907ab64f9c3335f6ff06f33b

.PHONY: install original test speed scaling memory parallel quick full analyze

install:  ## Install the pinned environment
	$(PYTHON) -m pip install -r requirements.txt

original:  ## Fetch the unmodified aeon source into external/aeon-original
	test -d external/aeon-original || git clone --quiet --depth 1 \
		https://github.com/aeon-toolkit/aeon.git external/aeon-original
	git -C external/aeon-original fetch --quiet --depth 1 origin $(ORIGINAL_COMMIT)
	git -C external/aeon-original checkout --quiet $(ORIGINAL_COMMIT)

test:  ## Check that the grouped path is bit-identical to the original
	$(PYTHON) -m pytest -q tests

speed:  ## fit_transform/transform timing on real UCR/UEA datasets
	$(PYTHON) benchmark.py speed

scaling:  ## fit_transform/transform timing on synthetic data of growing size
	$(PYTHON) benchmark.py scaling

memory:  ## Peak RSS of fit_transform+transform, original vs grouped
	$(PYTHON) benchmark.py memory

parallel:  ## Time and peak RSS with n_jobs = 1, 2, 4, original vs grouped
	$(PYTHON) benchmark.py parallel

quick:  ## A couple of minutes: one real dataset, two synthetic configs
	$(PYTHON) benchmark.py speed --datasets ArrowHead --results-dir results-quick
	$(PYTHON) benchmark.py scaling --configs small-a medium-a \
		--results-dir results-quick
	$(PYTHON) analyze.py --results-dir results-quick --output-dir report-quick

full:  ## The reported run (tens of minutes)
	$(PYTHON) benchmark.py speed
	$(PYTHON) benchmark.py scaling
	$(PYTHON) benchmark.py memory
	$(PYTHON) benchmark.py parallel

analyze:  ## Report from the results in results/ (seconds)
	$(PYTHON) analyze.py --results-dir results --output-dir analysis

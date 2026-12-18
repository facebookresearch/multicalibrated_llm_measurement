# Replication of "Multicalibration for Unbiased Model-Based Prevalence Estimation".
#
#   make all          run every analysis from the released model outputs and build the PDFs
#   make QUICK=1 all  smoke test with few bootstrap / learning-curve replicates
#
# Optional (not part of `all`; need API keys or a GPU):
#   make inference-opus    re-classify the CAP sample with Claude Opus 4.6 (Message Batches API)
#   make inference-llama   re-score the 105k CAP sample with Llama 3.3 70B (A100 80GB)
#   make finetune          re-train the XLM-R classifier (GPU or Apple MPS)

PYTHON ?= python
export PYTHONHASHSEED := 0

ifdef QUICK
BOOT_ACS := 4
BOOT_CAP := 4
BOOT_IPW := 2
LC_REPS  := 2
BOOT_TMP := 4
else
BOOT_ACS := 50
BOOT_CAP := 500
BOOT_IPW_ACS := 50
BOOT_IPW_CAP := 100
LC_REPS  := 50
BOOT_TMP := 100
endif
BOOT_IPW_ACS ?= $(BOOT_IPW)
BOOT_IPW_CAP ?= $(BOOT_IPW)
LC_REPS_ACS ?= $(LC_REPS)

CAPD := cap_analysis/data
IMG  := paper/images

.PHONY: all data simulation acs cap llama readme xlmr learning-curve temporal figures tables paper \
        inference-opus inference-llama finetune clean-results

all: simulation acs cap llama readme xlmr learning-curve temporal figures tables paper

# ---- data -------------------------------------------------------------------
# CAP corpora (comparativeagendas.net) -> cap_analysis/data/*_final.csv, full_sample.csv.
# ACS PUMS files are downloaded by folktables into data/acs on first use.
data: $(CAPD)/full_sample.csv data/acs/.later_years
$(CAPD)/full_sample.csv:
	$(PYTHON) cap_analysis/prepare_data.py --output-dir $(CAPD)
data/acs/.later_years:
	$(PYTHON) acs_analysis/download_acs_later.py
	touch $@

# ---- main analyses ------------------------------------------------------------
simulation:                      # Figure 1; SI Figures S2-S3; Table S5 (simulation)
	$(PYTHON) simulation/run_simulation.py

acs:                             # SI Table S2, Figure S1, Table S5 (ACS); Figure 2 inputs
	$(PYTHON) acs_analysis/run_acs.py
	$(PYTHON) acs_analysis/bootstrap_acs.py --n-boot $(BOOT_ACS)
	$(PYTHON) acs_analysis/ipw_trimmed.py --n-boot $(BOOT_IPW_ACS)

cap: $(CAPD)/full_sample.csv     # SI Table S3, Figure S4, Table S5 (CAP); Figure 2 inputs
	$(PYTHON) cap_analysis/opus/run_cap_opus.py
	$(PYTHON) cap_analysis/opus/bootstrap_cap_opus.py --n-boot $(BOOT_CAP)
	$(PYTHON) cap_analysis/opus/ipw_trimmed.py --n-boot $(BOOT_IPW_CAP)

llama: $(CAPD)/full_sample.csv   # SI Section S2, Table S1
	$(PYTHON) cap_analysis/llama/run_llama.py
	$(PYTHON) cap_analysis/llama/label_variant.py

readme:                          # SI Section S7, Table S4
	$(PYTHON) cap_analysis/readme_baseline.py | tee results/readme_baseline.txt

xlmr:                            # SI Section S11, Table S9 (fine-tuned classifier outputs)
	CAP_OUT_DIR=results/xlmr OPUS_BINARY=xlmr-finetuned-binary OPUS_PYN=xlmr-finetuned-pyn \
	  $(PYTHON) cap_analysis/opus/run_cap_opus.py
	CAP_OUT_DIR=results/xlmr OPUS_BINARY=xlmr-finetuned-binary OPUS_PYN=xlmr-finetuned-pyn \
	  $(PYTHON) cap_analysis/opus/bootstrap_cap_opus.py --n-boot $(BOOT_CAP)

learning-curve:                  # SI Section S9, Table S6 (Figure S5 in `figures`)
	$(PYTHON) cap_analysis/opus/learning_curve.py --reps $(LC_REPS)
	$(PYTHON) acs_analysis/learning_curve.py --reps $(LC_REPS_ACS)

temporal: data/acs/.later_years  # SI Section S10, Tables S7-S8
	$(PYTHON) cap_analysis/opus/temporal.py --boot $(BOOT_TMP)
	$(PYTHON) acs_analysis/temporal.py

# ---- figures, tables, PDFs ------------------------------------------------------
figures:                         # Figure 2, SI Figure S5
	$(PYTHON) paper/make_figure_combined.py
	$(PYTHON) paper/make_figure_learning_curve.py

tables:                          # numbers behind the SI tables -> results/si_tables.md
	$(PYTHON) paper/make_si_tables.py > /dev/null

paper:                           # paper/paper.pdf, paper/si_appendix.pdf (needs pandoc + LaTeX)
	cd paper && ./compile.sh

# ---- optional: model inference ----------------------------------------------------
inference-opus:
	for c in binary pyn; do \
	  $(PYTHON) cap_analysis/opus/inference/api_batch_inference.py prepare --campaign $$c && \
	  $(PYTHON) cap_analysis/opus/inference/api_batch_inference.py submit  --campaign $$c --tag full; \
	done
	@echo "Batches submitted. When done: api_batch_inference.py collect --campaign {binary,pyn} --tag full"

inference-llama: $(CAPD)/full_sample.csv
	$(PYTHON) cap_analysis/llama/inference/llm_inference_logprob.py \
	  --input $(CAPD)/full_sample.csv --output $(CAPD)/inference_output/llama-70b/full_scores.csv

finetune:
	KMP_DUPLICATE_LIB_OK=TRUE $(PYTHON) cap_analysis/finetuned/finetune_xlmr.py

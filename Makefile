BLOOD ?= $(HOME)/.blood/bin/blood

.PHONY: check test integration deps clean

check: deps
	$(BLOOD) check

test: deps
	$(BLOOD) test --release

integration:
	BLOOD="$(BLOOD)" TENSOR_UPSTREAM="$(TENSOR_UPSTREAM)" TENSOR_REPO="$(TENSOR_REPO)" TENSOR_REV="$(TENSOR_REV)" sh scripts/integration.sh

deps:
	$(BLOOD) pkg fetch

clean:
	rm -rf .blood

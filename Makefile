SITE ?= $(HOME)/Documents/mlavanga.github.io

.PHONY: install fetch run test smoke web clean

install:
	pip install -e ".[dev]"

fetch:
	python -m adme_lab.fetch

run:
	python -m adme_lab

test:
	pytest -q

smoke: run
	@test -f out/panel.json && test -d out/models && echo "smoke ok"

web:
	mkdir -p "$(SITE)/public/models/adme" "$(SITE)/app/data/admelab"
	cp out/models/*.onnx "$(SITE)/public/models/adme/"
	cp out/panel.json out/ad.json out/examples.json "$(SITE)/app/data/admelab/"
	@echo "copied model + data into $(SITE)"

clean:
	rm -rf out

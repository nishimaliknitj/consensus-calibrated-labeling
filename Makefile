.PHONY: install test example paper clean

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest -q

example:
	python examples/consensus_toy_example.py

paper:
	cd latex && pdflatex main.tex && pdflatex main.tex

clean:
	rm -rf .pytest_cache src/*.egg-info latex/*.aux latex/*.log latex/*.out

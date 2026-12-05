.PHONY: install test bench web build clean

install:
	python -m pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

test:
	python -m unittest discover -s tests -v

bench:
	python benchmarks/bench_token_efficiency.py

web:
	med-harness web

build:
	med-harness build

clean:
	rm -rf build dist *.egg-info .pytest_cache

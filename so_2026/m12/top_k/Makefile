
all: package.json test

test:
	npx biome check . --fix
	prettier -w *.ts *.json
	node --version
	npx jest

bench:
	npx tsx top_k_values_benchmark.ts  > /tmp/benchmark_results.csv

package.json: install

install:
	npm install --save-dev  @biomejs/biome
	npm install --save-dev  ts-jest @types/jest
	npm install --save-dev  heap-js
	npm install-scripts ls
	npm install-scripts approve @parcel/watcher

clean:
	rm -rf  node_modules/  package*.json

.PHONY: all test bench install clean

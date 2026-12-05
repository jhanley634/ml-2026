
all: package.json test

test:
	npx biome check . --fix
	prettier -w *.ts *.json
	node --version
	npx jest

package.json: install

install:
	npm install --save-dev  @biomejs/biome
	npm install --save-dev  ts-jest @types/jest
	npm install --save-dev  heap-js
	npm install-scripts ls
	npm install-scripts approve @parcel/watcher

clean:
	rm -rf  node_modules/  package*.json

.PHONY: all test install clean

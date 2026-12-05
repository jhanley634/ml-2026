
all: test

test:
	npx biome check . --fix
	prettier -w *.ts
	pwd
	node --version
	npx tsx top_k_elements_test.ts

install:
	npm install --save-dev  @biomejs/biome
	npm install --save-dev  ts-jest @types/jest

import { topNValues } from "./top_k_values.ts";

function generateRandomArray(size: number): number[] {
  return Array.from({ length: size }, () =>
    Math.floor(Math.random() * 1000000),
  );
}

function measureTopNValues(arr: number[], n: number): number {
  const start = performance.now();
  topNValues(arr, n);
  const elapsed = performance.now() - start;
  return elapsed;
}

function runBenchmark(): void {
  console.log("m,n,time_ms"); // CSV header

  const testCases = [];
  for (let m = 1; m <= 2 ** 22; m *= 2) {
    for (let n = 1; n <= m / 1024; n *= 2) {
      testCases.push({ M: m, N: n });
    }
  }

  for (const { M, N } of testCases) {
    const arr = generateRandomArray(M);
    const timeMs = measureTopNValues(arr, N);
    console.log(`${M},${N},${timeMs.toFixed(4)}`);
  }
}

runBenchmark();

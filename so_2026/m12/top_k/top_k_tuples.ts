// from https://stackoverflow.com/questions/80019766/get-the-n-largest-elements

import { createMinHeapTuple } from "./heap_util.ts";

// Given N, and an input vector of M integers, returns N 2-tuples of
// the form (val, idx), corresponding to the N largest values.
// If multiple elements are tied, arbitrarily choose among them.
// Time complexity: O(M log N)
// Space complexity: O(N)
// (This "top N" problem is often referred to as a "top K" problem.)
//
export function topNTuples(arr: number[], n: number): [number, number][] {
  validateArgs(arr, n);

  const heap = createMinHeapTuple();

  for (let i = 0; i < arr.length; i++) {
    const val = arr[i];
    const entry: [number, number] = [val, i];

    if (heap.size() < n) {
      heap.push(entry);
    } else {
      const minEntry = heap.peek();
      if (minEntry !== undefined && val > minEntry[0]) {
        heap.pop();
        heap.push(entry);
      }
    }
  }

  // Extract elements from heap in ascending order, then reverse for descending
  const result: [number, number][] = [];
  while (heap.size() > 0) {
    const popped = heap.pop();
    if (popped !== undefined) {
      result.push(popped);
    }
  }

  return result.reverse();
}

function validateArgs(arr: number[], n: number): void {
  if (n < 1) {
    throw new Error("Must request a positive number of elements");
  }
  if (n > arr.length) {
    throw new Error(
      `Requested top ${n} elements from an array of length ${arr.length}.`,
    );
  }
}

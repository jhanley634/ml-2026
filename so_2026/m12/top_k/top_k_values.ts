// from https://stackoverflow.com/questions/80019766/get-the-n-largest-elements

import { createMinHeap, validateArgs } from "./heap_util.ts";

// Given N, and an input vector of M integers, returns the N largest values.
// Time complexity: O(M log N)
// Space complexity: O(N)
// (This "top N" problem is often referred to as a "top K" problem.)
//
export function topNValues(arr: number[], n: number): number[] {
  validateArgs(arr, n);

  const heap = createMinHeap<number>();

  for (let i = 0; i < arr.length; i++) {
    const val = arr[i];

    if (heap.size() < n) {
      heap.push(val);
    } else {
      const minVal = heap.peek();
      if (minVal !== undefined && val > minVal) {
        heap.pop();
        heap.push(val);
      }
    }
  }

  const result: number[] = [];
  while (heap.size() > 0) {
    const popped = heap.pop();
    if (popped !== undefined) {
      result.push(popped);
    }
  }

  return result.reverse();
}

import { Heap } from "heap-js";

export function createMinHeap<T extends number>(): Heap<T> {
  return new Heap<T>((a, b) => a - b);
}

export function createMinHeapTuple(): Heap<[number, number]> {
  return new Heap<[number, number]>((a, b) => a[0] - b[0]);
}

export function validateArgs(arr: number[], n: number): void {
  if (n < 1) {
    throw new Error("Must request a positive number of elements");
  }
  if (n > arr.length) {
    throw new Error(
      `Requested top ${n} elements from an array of length ${arr.length}.`,
    );
  }
}

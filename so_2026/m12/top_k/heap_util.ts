import { Heap } from "heap-js";

export function maxHeapTupleComparator<T extends [number, number]>(
  a: T,
  b: T,
): number {
  return b[0] - a[0];
}

export function createMaxHeapTuple(): Heap<[number, number]> {
  return new Heap<[number, number]>(maxHeapTupleComparator);
}

export function createMaxHeap<T extends number>(): Heap<T> {
  return new Heap<T>((a, b) => b - a); // Max heap using reverse comparison
}

export function createMinHeap<T extends number>(): Heap<T> {
  return new Heap<T>((a, b) => a - b); // Min heap using normal comparison
}

export function createMinHeapTuple(): Heap<[number, number]> {
  return new Heap<[number, number]>((a, b) => a[0] - b[0]);
}

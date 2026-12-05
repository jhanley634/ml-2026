// from https://stackoverflow.com/questions/80019766/get-the-n-largest-elements

export class MinHeap<T> {
  private heap: T[] = [];

  constructor(private compare: (a: T, b: T) => number) {}

  get size(): number {
    return this.heap.length;
  }

  push(value: T): void {
    this.heap.push(value);
    this.heapifyUp(this.heap.length - 1);
  }

  pop(): T {
    if (this.heap.length === 0) {
      throw new Error("Heap is empty");
    }

    if (this.heap.length === 1) {
      return this.heap.pop() as T;
    }

    const result = this.heap[0];
    this.heap[0] = this.heap.pop() as T;
    this.heapifyDown(0);
    return result;
  }

  peek(): T {
    if (this.heap.length === 0) {
      throw new Error("Heap is empty");
    }
    return this.heap[0];
  }

  private heapifyUp(index: number): void {
    while (index > 0) {
      const parentIndex = Math.floor((index - 1) / 2);
      if (this.compare(this.heap[index], this.heap[parentIndex]) >= 0) {
        break;
      }
      [this.heap[index], this.heap[parentIndex]] = [
        this.heap[parentIndex],
        this.heap[index],
      ];
      index = parentIndex;
    }
  }

  private heapifyDown(index: number): void {
    const lastIndex = this.heap.length - 1;
    while (true) {
      const leftChildIndex = 2 * index + 1;
      const rightChildIndex = 2 * index + 2;
      let smallestIndex = index;

      if (
        leftChildIndex <= lastIndex &&
        this.compare(this.heap[leftChildIndex], this.heap[smallestIndex]) < 0
      ) {
        smallestIndex = leftChildIndex;
      }

      if (
        rightChildIndex <= lastIndex &&
        this.compare(this.heap[rightChildIndex], this.heap[smallestIndex]) < 0
      ) {
        smallestIndex = rightChildIndex;
      }

      if (smallestIndex === index) break;
      [this.heap[index], this.heap[smallestIndex]] = [
        this.heap[smallestIndex],
        this.heap[index],
      ];
      index = smallestIndex;
    }
  }
}

// Given N, and an input vector of M integers, returns M 2-tuples of
// the form (val, idx), corresponding to the N largest values.
// If multiple elements are tied, arbitrarily choose among them.
// (This "top N" problem is often referred to as a "top K" problem.)
//
export function topNValues(arr: number[], n: number): [number, number][] {
  if (n < 1) {
    throw new Error("Must request a positive number of elements");
  }
  if (n > arr.length) {
    throw new Error(
      `Requested top ${n} elements from an array of length ${arr.length}.`,
    );
  }

  const heap = new MinHeap<[number, number]>((a, b) => a[0] - b[0]);

  // Process each element
  for (let i = 0; i < arr.length; i++) {
    const val = arr[i];
    const entry: [number, number] = [val, i];

    if (heap.size < n) {
      heap.push(entry);
    } else if (val > heap.peek()[0]) {
      heap.pop();
      heap.push(entry);
    }
  }

  // Extract elements from heap and reverse to get descending order
  const result: [number, number][] = [];
  while (heap.size > 0) {
    result.push(heap.pop());
  }
  return result.reverse();
}

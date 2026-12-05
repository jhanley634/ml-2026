// from https://stackoverflow.com/questions/80019766/get-the-n-largest-elements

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

  // Min-heap to store top N elements
  const heap: [number, number][] = [];

  const heapifyUp = (index: number) => {
    while (index > 0) {
      const parentIndex = Math.floor((index - 1) / 2);
      if (heap[index][0] >= heap[parentIndex][0]) break;
      [heap[index], heap[parentIndex]] = [heap[parentIndex], heap[index]];
      index = parentIndex;
    }
  };

  const heapifyDown = (index: number) => {
    const lastIndex = heap.length - 1;
    while (true) {
      const leftChildIndex = 2 * index + 1;
      const rightChildIndex = 2 * index + 2;
      let smallestIndex = index;

      if (
        leftChildIndex <= lastIndex &&
        heap[leftChildIndex][0] < heap[smallestIndex][0]
      ) {
        smallestIndex = leftChildIndex;
      }

      if (
        rightChildIndex <= lastIndex &&
        heap[rightChildIndex][0] < heap[smallestIndex][0]
      ) {
        smallestIndex = rightChildIndex;
      }

      if (smallestIndex === index) break;
      [heap[index], heap[smallestIndex]] = [heap[smallestIndex], heap[index]];
      index = smallestIndex;
    }
  };

  const push = ([val, idx]: [number, number]) => {
    heap.push([val, idx]);
    heapifyUp(heap.length - 1);
  };

  const pop = (): [number, number] => {
    if (heap.length === 0) {
      throw new Error("Heap is empty");
    }

    const result = heap[0];
    if (heap.length === 1) {
      heap.pop();
      return result;
    }

    heap[0] = heap.pop() as [number, number];
    heapifyDown(0);
    return result;
  };

  // Process each element
  for (let i = 0; i < arr.length; i++) {
    const val = arr[i];
    const entry: [number, number] = [val, i];

    if (heap.length < n) {
      push(entry);
    } else if (val > heap[0][0]) {
      pop();
      push(entry);
    }
  }

  // Extract elements from heap and reverse to get descending order
  const result: [number, number][] = [];
  while (heap.length > 0) {
    result.push(pop());
  }
  return result.reverse();
}

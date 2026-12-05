import { createMaxHeap } from "./heap_util.ts";
import { topNTuples } from "./top_k_tuples.ts";

describe("Heap", () => {
  test("should maintain heap property", () => {
    const heap = createMaxHeap<number>();

    for (const value of [5, 3, 8, 1]) {
      heap.push(value);
    }

    expect(heap.pop()).toBe(8);
    expect(heap.pop()).toBe(5);
    expect(heap.pop()).toBe(3);
    expect(heap.pop()).toBe(1);
  });

  test("should handle peek operation", () => {
    const heap = createMaxHeap<number>();

    for (const value of [5, 3, 8]) {
      heap.push(value);
    }

    expect(heap.peek()).toBe(8);
    expect(heap.size()).toBe(3);
  });
});

describe("topNTuples", () => {
  test("should return top 3 values with indices from array", () => {
    const vec = [13, 12, 42, 1871, 134, 89];
    const result = topNTuples(vec, 3);
    expect(result).toEqual([
      [1871, 3],
      [134, 4],
      [89, 5],
    ]);
  });

  test("should handle case where N > M", () => {
    expect(() => topNTuples([1, 2, 3], 5)).toThrow(
      "Requested top 5 elements from an array of length 3.",
    );
  });

  test("should handle case where N == M", () => {
    const result = topNTuples([5, 1, 9, 3], 4);
    expect(result).toEqual([
      [9, 2],
      [5, 0],
      [3, 3],
      [1, 1],
    ]);
  });

  test("should handle duplicates", () => {
    const result = topNTuples([1, 2, 2, 3, 3, 3, 3], 3);
    expect(result).toEqual([
      [3, 3],
      [3, 5],
      [3, 4],
    ]);
  });

  test("should handle negative numbers", () => {
    const result = topNTuples([-1, -5, 3, 0, 2], 2);
    expect(result).toEqual([
      [3, 2],
      [2, 4],
    ]);
  });

  test("should handle empty input vector", () => {
    expect(() => topNTuples([], 3)).toThrow(
      "Requested top 3 elements from an array of length 0.",
    );
  });

  test("should handle N == 0", () => {
    expect(() => topNTuples([1, 2, 3], 0)).toThrow(
      "Must request a positive number of elements",
    );
  });
});

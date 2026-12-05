import { Heap } from "heap-js";
import { topNValues } from "./top_k_elements.ts";

describe("MinHeap", () => {
  test("should maintain min-heap property", () => {
    const heap = new Heap<number>((a, b) => a - b);

    heap.push(5);
    heap.push(3);
    heap.push(8);
    heap.push(1);

    expect(heap.pop()).toBe(1);
    expect(heap.pop()).toBe(3);
    expect(heap.pop()).toBe(5);
    expect(heap.pop()).toBe(8);
  });

  test("should handle peek operation", () => {
    const heap = new Heap<number>((a, b) => a - b);

    heap.push(5);
    heap.push(3);
    heap.push(8);

    expect(heap.peek()).toBe(3);
    expect(heap.size()).toBe(3);
  });
});

describe("topNValues", () => {
  test("should return top 3 values with indices from array", () => {
    const result = topNValues([13, 12, 42, 1871, 134, 89], 3);
    expect(result).toEqual([
      [1871, 3],
      [134, 4],
      [89, 5],
    ]);
  });

  test("should handle case where N > M", () => {
    expect(() => topNValues([1, 2, 3], 5)).toThrow(
      "Requested top 5 elements from an array of length 3.",
    );
  });

  test("should handle case where N == M", () => {
    const result = topNValues([5, 1, 9, 3], 4);
    expect(result).toEqual([
      [9, 2],
      [5, 0],
      [3, 3],
      [1, 1],
    ]);
  });

  test("should handle duplicates", () => {
    const result = topNValues([1, 2, 2, 3, 3, 3, 3], 3);
    expect(result).toEqual([
      [3, 3],
      [3, 5],
      [3, 4],
    ]);
  });

  test("should handle negative numbers", () => {
    const result = topNValues([-1, -5, 3, 0, 2], 2);
    expect(result).toEqual([
      [3, 2],
      [2, 4],
    ]);
  });

  test("should handle empty input vector", () => {
    expect(() => topNValues([], 3)).toThrow(
      "Requested top 3 elements from an array of length 0.",
    );
  });

  test("should handle N == 0", () => {
    expect(() => topNValues([1, 2, 3], 0)).toThrow(
      "Must request a positive number of elements",
    );
  });
});

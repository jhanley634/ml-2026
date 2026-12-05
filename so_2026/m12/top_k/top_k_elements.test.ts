import { topNValues } from "./top_k_elements.ts";

describe("topNValues", () => {
  test("should return top 3 values from array", () => {
    const result = topNValues([13, 12, 42, 1871, 134, 89], 3);
    expect(result).toEqual([1871, 134, 89]);
  });

  test("should handle case where N > M", () => {
    const result = topNValues([1, 2, 3], 5);
    expect(result).toEqual([3, 2, 1]);
  });

  test("should handle case where N == M", () => {
    const result = topNValues([5, 1, 9, 3], 4);
    expect(result).toEqual([9, 5, 3, 1]);
  });

  test("should handle duplicates", () => {
    const result = topNValues([1, 2, 2, 3, 3, 3], 3);
    expect(result).toEqual([3, 3, 3]);
  });

  test("should handle negative numbers", () => {
    const result = topNValues([-1, -5, 3, 0, 2], 2);
    expect(result).toEqual([3, 2]);
  });

  test("should handle empty input vector", () => {
    const result = topNValues([], 3);
    expect(result).toEqual([]);
  });

  test("should handle N == 0", () => {
    const result = topNValues([1, 2, 3], 0);
    expect(result).toEqual([]);
  });
});

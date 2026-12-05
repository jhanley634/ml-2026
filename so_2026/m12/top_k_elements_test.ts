import { topNValues } from "./top_k_elements";

// Test suite
function runTests() {
  console.log("Testing topNValues function:");

  let result = topNValues([13, 12, 42, 1871, 134, 89], 3);
  console.log("Test 1:", result); // Expected: [1871, 134, 89]

  // N > M
  result = topNValues([1, 2, 3], 5);
  console.log("Test 2:", result); // Expected: [3, 2, 1]

  // N == M
  result = topNValues([5, 1, 9, 3], 4);
  console.log("Test 3:", result); // Expected: [9, 5, 3, 1]

  // dups
  result = topNValues([1, 2, 2, 3, 3, 3], 3);
  console.log("Test 4:", result); // Expected: [3, 3, 3]

  // negatives
  result = topNValues([-1, -5, 3, 0, 2], 2);
  console.log("Test 5:", result); // Expected: [3, 2]

  // empty
  result = topNValues([], 3);
  console.log("Test 6:", result); // Expected: []

  // N == 0
  result = topNValues([1, 2, 3], 0);
  console.log("Test 7:", result); // Expected: []

  console.log("\nAll tests completed!");
}

runTests();

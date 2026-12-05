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
  const indexedArr = arr.map((val, idx) => [val, idx] as [number, number]);
  indexedArr.sort((a, b) => b[0] - a[0]);

  // Return the top N
  return indexedArr.slice(0, n);
}

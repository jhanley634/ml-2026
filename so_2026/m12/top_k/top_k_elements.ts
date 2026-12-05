// from https://stackoverflow.com/questions/80019766/get-the-n-largest-elements

// Given N, and an input vector of M integers, returns M 2-tuples of
// the form (val, idx), corresponding to the N largest values.
// If multiple elements are tied, arbitrarily choose among them.
// We can assert that M >= N.
// (This "top N" problem is often referred to as a "top K" problem.)

export function topNValues(arr: number[], n: number): number[] {
  if (n <= 0 || arr.length === 0) {
    return [];
  }
  const sortedArr = [...arr].sort((a, b) => b - a);
  return sortedArr.slice(0, n);
}

export default {
  preset: "ts-jest",
  testEnvironment: "node",
  testMatch: ["**/*.test.ts", "**/*.spec.ts"],
  collectCoverageFrom: ["**/*.ts", "!**/node_modules/**"],
  transform: {
    "^.+\\.tsx?$": "ts-jest",
  },
};

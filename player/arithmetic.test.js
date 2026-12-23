const test = require("node:test");
const assert = require("node:assert/strict");
const { parse, evaluate, signed, exactZ } = require("./arithmetic.js");

const last = (expression, mode, routes) => evaluate(parse(expression), mode, routes).at(-1);

test("Indicative Zero preserves balanced evidence and can redirect the remainder", () => {
  const step = last("−4 + 8");
  assert.equal(step.cut, 0.5);
  assert.deepEqual(step.at(step.cut), [4, 4, 0]);
  assert.equal(signed(step.hub), 0);
  assert.equal(step.remainder, 4);
  assert.deepEqual(step.finish, [8, 4, 0]);
  const rerouted = last("−4 + 8", "retain", [2]);
  assert.deepEqual(rerouted.finish, [4, 4, 4]);
  assert.deepEqual(exactZ(rerouted.out), [0, 0]);
  assert.deepEqual(last("−4 + 8", "cancel").hub, [0, 0, 0]);
});

test("grouping affects tripod cancellation", () => {
  const left = "(−3 + 5) + |4",
    right = "−3 + (5 + |4)";
  for (const input of [left, right]) assert.deepEqual(last(input).finish, [5, 3, 4]);
  assert.deepEqual(last(left, "cancel").finish, [0, 0, 2]);
  assert.deepEqual(last(right, "cancel").finish, [0, 2, 0]);
});

test("subtraction swaps the first two arms and respects precedence", () => {
  assert.deepEqual(last("2 - |5").finish, [2, 0, 5]);
  assert.deepEqual(last("2 - |5", "cancel").finish, [0, 0, 3]);
  assert.deepEqual(last("2 - 3 * 4").finish, [2, 12, 0]);
  assert.deepEqual(last("(2 - 3) * 4").finish, [8, 12, 0]);
});

test("the third arm rotates in cyclic multiplication and absorbs in tripod arithmetic", () => {
  assert.deepEqual(last("|2 × |3").finish, [0, 6, 0]);
  assert.deepEqual(last("|2 × |3", "cancel").finish, [0, 0, 6]);
  assert.deepEqual(last("|6 ÷ |2").finish, [3, 0, 0]);
  assert.deepEqual(last("|6 ÷ |2", "cancel").finish, [0, 0, 3]);
});

test("cyclic division recovers mixed states with exact rational coordinates", () => {
  const step = last("((1 + |2) * (3 - 1)) / (3 - 1)");
  assert.deepEqual(step.finish, [1, 0, 2]);
  assert.deepEqual(last("0.1 / 3").out, { v: [1n, 0n, 0n], d: 30n });
});

test("division distinguishes zero, singular and inadmissible quotients", () => {
  for (const mode of ["retain", "cancel"]) assert.equal(last("1 / 0", mode).short, "Divisor is 0");
  assert.equal(last("1 / (1 + |1)").short, "Outside cone");
  assert.equal(last("1 / (1 - 1 + |1)").short, "No solution");
  assert.equal(last("(1 - 1 + |1) / (1 - 1 + |1)").short, "Nonunique");
  assert.deepEqual(last("0 / (1 - 1 + |1)").finish, [0, 0, 0]);
});

test("the billion limit applies to input terms, not intermediate values", () => {
  assert.deepEqual(last("|1000000000 * 2").finish, [0, 0, 2000000000]);
  for (const input of ["1000000000.001", "-1000000001", "0.0001", "|", "(2 +", "4 ** 3"])
    assert.throws(() => parse(input));
});

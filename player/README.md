# Pleccative Expression Player

[Open the live player](https://pleccative-four-operations.amusedgala3.chatgpt.site/) or run the same arithmetic offline.

## Run locally

Download and extract the [repository ZIP](https://github.com/ChidiOkoene/afa-evidential-metacognition-pleccative/archive/refs/heads/main.zip) or clone the repository. Open `player/index.html` in a modern browser. Keep the two scripts and stylesheet beside it. There is no build step, server, or package installation. Reloading the local page resets playback.

Try `−4 + 8` in **3D cyclic arithmetic** with **Pause at the hub** enabled. At Indicative Zero the state is `(4, 4, 0)`. The signed value is zero because the first two coordinates match. Continue automatically to reach `(8, 4, 0)`, or send the remaining four units to the pleccative arm to reach `(4, 4, 4)`.

## Follow the arithmetic

[arithmetic.js](arithmetic.js) contains the parser and both rule sets. States are ordered as `(positive, negative, pleccative)`. Each input magnitude can be at most 1,000,000,000 with up to three decimal places. The evaluator stores exact integer numerators and a shared denominator using JavaScript BigInt. The animation uses approximate coordinates.

- **Addition and subtraction** — `addOp` tracks the crossing and the remaining magnitude. Subtraction swaps the positive and negative components of the right operand first. Cyclic mode keeps all components. Tripod mode cancels unlike arms, so grouping can change the result.
- **Multiplication** — `convolution` implements the cyclic product. Try `|2 × |3` to see the negative arm in cyclic mode and the pleccative arm in tripod mode.
- **Division** — `ratioOp` looks for a unique nonnegative cyclic quotient. Try `1 / (1 + |1)` to see a solution outside the allowed region. Tripod division uses a magnitude and arm convention, which need not invert multiplication. Both modes reject the zero divisor.

[player.js](player.js) draws the state, the complex projection and the normalized simplex, and handles playback. [index.html](index.html) and [player.css](player.css) define the page and layout.

## Inspect a step

With Node.js 20 or newer, run `node` from the repository root and enter

```js
const { parse, evaluate } = require("./player/arithmetic.js");
const tree = parse("-4 + 8");
const [step] = evaluate(tree, "retain");
step.hub;    // [4, 4, 0]
step.finish; // [8, 4, 0]
evaluate(tree, "retain", [2])[0].finish; // [4, 4, 4]
```

Use `"cancel"` for tripod arithmetic. Route choices are indexed by operation in evaluation order. Use 0 for positive, 1 for negative, 2 for pleccative, or leave the choice unset to follow the default path.

Run the [tests](arithmetic.test.js) from the repository root with `node --test player/arithmetic.test.js`.

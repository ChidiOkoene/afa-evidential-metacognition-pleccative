// Shared by the browser player and the Node tests. No DOM or external dependencies.
const PleccativeArithmetic = (() => {
  "use strict";
  const fmt = (x, n = 3) => {
    if (!Number.isFinite(x)) return "—";
    if (x === 0) return "0";
    if (Math.abs(x) < 0.001 || Math.abs(x) >= 1e12) return x.toExponential(2).replaceAll("-", "−");
    return Number(x.toFixed(n)).toString().replace("-", "−");
  };
  const sign = (v, n = 3) => (v > 0 ? "+" : "") + fmt(v, n);
  const triple = (a) => "(" + a.map((v) => fmt(v)).join(", ") + ")";
  const sum = (a) => a[0] + a[1] + a[2];
  const clean = (x) => x;
  const signed = (a) => clean(a[0] - a[1]);
  const zero = (a) => !signed(a) && !clean(a[1] - a[2]);

  // Real and imaginary parts of p + n*omega^2 + l*omega, with omega = exp(2*pi*i/3).
  const calc = ([p, n, l]) => [p - (n + l) / 2, (Math.sqrt(3) * (l - n)) / 2];
  function complex([x, y]) {
    return fmt(x, 3) + (y === 0 ? "" : (y < 0 ? " − " : " + ") + fmt(Math.abs(y), 3) + "i");
  }
  const none = () => [0, 0, 0];
  const ray = (i, m) => [0, 1, 2].map((j) => (i === j ? m : 0));
  const arm = (v) => v.findIndex((x) => x > 0);

  // Negation swaps positive and negative. The pleccative component stays fixed.
  const flip = (v) => [v[1], v[0], v[2]];
  const plus = (a, b) => a.map((v, i) => clean(v + b[i]));
  const unit = (a, t) => a.map((x) => clean(x * t));
  const lerp = (a, b, t) =>
    t === 0 ? a : t === 1 ? b : a.map((x, i) => clean(x + (b[i] - x) * t));
  const show = (v) => (!v ? "Undefined" : sum(v) ? ["+", "−", "|"][arm(v)] + fmt(sum(v)) : "0");

  // Precedence climbing. Operation IDs follow evaluation order and index the route choices.
  function parse(input) {
    if (typeof input !== "string" || input.length > 240) throw Error("Use up to 240 characters.");
    const src = input
      .replace(/[−–—﹣－]/g, "-")
      .replace(/[∣｜]/g, "|")
      .replace(/[⊕＋]/g, "+")
      .replace(/[×·⋅∗✕]/g, "*")
      .replace(/[÷∕]/g, "/");
    let i = 0,
      steps = 0,
      terms = 0;
    const skip = () => {
      while (i < src.length && /\s/.test(src[i])) i++;
    };
    function fail(msg) {
      throw Error(msg + " Position " + (i + 1) + ".");
    }
    function atom(depth) {
      if (depth > 16) fail("Use fewer nested parentheses.");
      skip();
      const begin = i;
      let neg = false;
      if (src[i] === "+" || src[i] === "-") {
        neg = src[i++] === "-";
        skip();
      }
      let node;
      if (src[i] === "(") {
        i++;
        node = expression(depth + 1);
        skip();
        if (src[i] !== ")") fail("Missing closing parenthesis.");
        i++;
      } else {
        const plec = src[i] === "|";
        if (plec) {
          i++;
          skip();
        }
        const m = /^(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)/.exec(src.slice(i));
        if (!m)
          fail(
            plec ? "Enter a magnitude after |." : "Expected a number, | magnitude or parenthesis.",
          );
        const number = Number(m[0]);
        if (number > 1000000000 || (m[0].split(".")[1] || "").length > 3)
          fail("Use magnitudes up to 1,000,000,000 with at most three decimal places.");
        i += m[0].length;
        if (++terms > 24) fail("Use up to 24 terms.");
        node = { v: ray(plec ? 2 : 0, number) };
      }
      node.neg = !!node.neg !== neg;
      node.begin = begin;
      return node;
    }
    function expression(depth, priority = 0) {
      let a = atom(depth);
      skip();
      const prec = { "+": 1, "-": 1, "*": 2, "/": 2 };
      while (prec[src[i]] > priority) {
        const op = src[i++],
          b = expression(depth, prec[op]);
        const label = src
          .slice(a.begin, i)
          .replace(/-/g, "−")
          .replaceAll("*", "×")
          .replaceAll("/", "÷")
          .trim();
        a = { left: a, right: b, op, begin: a.begin, id: steps++, label };
        skip();
      }
      return a;
    }
    if (!src.trim()) throw Error("Enter an expression, for example −4 + 8.");
    const tree = expression(0);
    skip();
    if (i < src.length) fail("Expected +, −, × or ÷ between terms.");
    if (tree.v || tree.neg) {
      return {
        left: { v: none() },
        right: tree,
        op: "+",
        label: input.trim(),
        id: steps++,
        literal: true,
      };
    }
    return tree;
  }

  // Exact states hold three integer numerators and a shared positive denominator.
  const absBig = (x) => (x < 0n ? -x : x);
  function gcd(a, b) {
    a = absBig(a);
    b = absBig(b);
    while (b) [a, b] = [b, a % b];
    return a;
  }
  function state(v, d = 1n) {
    const k = v.reduce(gcd, d);
    return { v: v.map((x) => x / k), d: d / k };
  }
  const fromDigits = (v) =>
    state(
      v.map((n) => BigInt(Math.round(n * 1000))),
      1000n,
    );
  const mass = (a) => a.v[0] + a.v[1] + a.v[2];
  const net = (a) => a.v[0] - a.v[1];
  const swap = (a) => state(flip(a.v), a.d);
  const idx = (a) => a.v.findIndex((n) => n > 0n);
  const pure = (i, n, d) =>
    state(
      [0, 1, 2].map((j) => (i === j ? n : 0n)),
      d,
    );
  const empty = () => state([0n, 0n, 0n]);
  function ratio(x, d) {
    if (x === 0n) return 0;
    if (x < 0n) return -ratio(-x, d);
    if (x < 10n ** 300n && d < 10n ** 300n) return Number(x) / Number(d);
    const a = String(x),
      b = String(d);
    return (
      (Number(a.slice(0, 16)) / Number(b.slice(0, 16))) *
      10 ** (Math.max(0, a.length - 16) - Math.max(0, b.length - 16))
    );
  }
  const coords = (a) => (a ? a.v.map((n) => ratio(n, a.d)) : null);
  const exactZ = (a) => [
    ratio(2n * a.v[0] - a.v[1] - a.v[2], 2n * a.d),
    Math.sqrt(3) * ratio(a.v[2] - a.v[1], 2n * a.d),
  ];
  const combine = (a, b) =>
    state(
      a.v.map((v, i) => v * b.d + b.v[i] * a.d),
      a.d * b.d,
    );
  const byFraction = (a, n, d) =>
    state(
      a.v.map((x) => x * n),
      a.d * d,
    );
  const sym = { "+": "⊕", "-": "−", "*": "×", "/": "÷" };

  // Cyclic basis product in (positive, negative, pleccative) order. The third arm squared gives the second.
  function convolution(a, b) {
    const [p, n, l] = a.v,
      [x, y, z] = b.v;
    return state([p * x + n * z + l * y, p * y + n * x + l * z, p * z + l * x + n * y], a.d * b.d);
  }

  // Tripod uses an absorbing third arm. Cyclic division instead solves quotient * b = a.
  function ratioOp(a, b, mode, op) {
    const div = op === "/";
    if (div && !mass(b))
      return { problem: "Division by the zero state is undefined.", short: "Divisor is 0" };
    if (mode === "cancel") {
      const i = idx(a),
        j = idx(b);
      const k = i === 2 || j === 2 ? 2 : i === j ? 0 : 1;
      const out = div
        ? pure(k, mass(a) * b.d, a.d * mass(b))
        : pure(k, mass(a) * mass(b), a.d * b.d);
      return {
        out,
        kind:
          div && j === 2
            ? "Tripod convention · divide magnitudes and keep the pleccative arm. This rule has no unique inverse."
            : (div ? "Divide" : "Multiply") +
              " magnitudes · " +
              (i === 2 || j === 2 ? "pleccative arm absorbs" : "combine signs"),
      };
    }
    if (!div)
      return {
        out: convolution(a, b),
        kind:
          "Cyclic product · " +
          (b.v.filter((x) => x > 0n).length > 1
            ? "weighted mix of three rotations"
            : !mass(b)
              ? "zero factor"
              : idx(b) === 0
                ? "scale only"
                : idx(b) === 2
                  ? "one 120° turn"
                  : "two 120° turns"),
      };
    const [x, y, z] = b.v;

    // The circulant product matrix is singular for a balanced divisor. Treat that case separately.
    const det = (x + y + z) * (x * x + y * y + z * z - x * y - y * z - z * x);
    if (!det) {
      if (!mass(a))
        return {
          out: empty(),
          kind: "Only the zero state yields zero mass · complex division undefined",
          zUndefined: true,
        };
      const balanced = a.v[0] === a.v[1] && a.v[1] === a.v[2];
      return {
        problem: balanced
          ? "Many 3D quotients · a balanced divisor erases the distribution."
          : "No 3D quotient · a balanced divisor can only produce a balanced state.",
        short: balanced ? "Nonunique" : "No solution",
        zUndefined: true,
      };
    }
    const inv = state(
      [x * x - y * z, z * z - x * y, y * y - x * z].map((v) => v * b.d),
      det,
    );
    const out = convolution(a, inv);
    if (out.v.some((x) => x < 0n))
      return {
        problem:
          "No nonnegative 3D quotient · the unique solution " +
          triple(coords(out)) +
          " has a negative coordinate.",
        short: "Outside cone",
        zOnly: exactZ(out),
      };
    return { out, kind: "Cyclic division · quotient × divisor recovers the dividend" };
  }

  // Locate the hub before routing. Retained states cross p = n. Unlike tripod arms cancel to the origin.
  function addOp(a, b, mode, choice) {
    let out,
      mid = null,
      num = 0n,
      den = 1n;
    const ma = mass(a),
      mb = mass(b);
    if (mode === "retain") {
      out = combine(a, b);
      if (mb && net(a) === 0n) mid = a;
      else if (net(a) && net(a) * net(out) <= 0n) {
        num = absBig(net(a)) * b.d;
        den = absBig(net(b)) * a.d;
        mid = combine(a, byFraction(b, num, den));
      }
    } else if (!ma || !mb || idx(a) === idx(b)) {
      out = combine(a, b);
      if (!ma && mb) mid = a;
    } else {
      const diff = ma * b.d - mb * a.d;
      out = pure(diff >= 0n ? idx(a) : idx(b), absBig(diff), a.d * b.d);
      if (diff <= 0n) {
        num = ma * b.d;
        den = mb * a.d;
        mid = empty();
      }
    }

    // Only the unconsumed portion of the second operand can change destination.
    const reroutable = !!mid && num < den && mb > 0n;
    const cut = mid ? ratio(num, den) : null;
    const r = mb * (den - num),
      rd = den * b.d;
    const chosen = reroutable && [0, 1, 2].includes(choice) ? choice : -1;
    if (chosen >= 0) out = combine(mid, pure(chosen, r, rd));
    return {
      out,
      cut,
      hub: coords(mid),
      chosen,
      remainder: reroutable ? ratio(r, rd) : 0,
      reroutable,
    };
  }

  // Walk both operands first. Each step keeps the exact result in out and display coordinates in finish.
  function evaluate(tree, mode = "retain", routes = []) {
    const steps = [];
    function walk(node) {
      if (node.v) {
        const x = fromDigits(node.v);
        return node.neg ? swap(x) : x;
      }
      const a = walk(node.left),
        right = walk(node.right),
        b = node.op === "-" && right ? swap(right) : right;
      const product = node.op === "*" || node.op === "/";
      let info;
      if (!a || !b)
        info = {
          problem: "An earlier step has no unique result in this model.",
          short: "Unavailable",
        };
      else if (product) info = ratioOp(a, b, mode, node.op);
      else info = addOp(a, b, mode, node.literal ? null : routes[node.id]);
      const result = info.out;
      const finish = coords(result);
      if (
        finish &&
        finish.some((x, i) => !Number.isFinite(x) || x > 1e110 || (x === 0 && result.v[i] !== 0n))
      ) {
        info = {
          problem: "Magnitude exceeds the display range. Try smaller factors.",
          short: "Out of range",
        };
      }
      const item = {
        a: coords(a),
        b: coords(right),
        cut: null,
        reroutable: false,
        hub: null,
        chosen: -1,
        ...info,
        finish: info.out ? finish : null,
        op: node.op,
        product,
        label: node.label,
        id: node.id,
        literal: node.literal,
      };
      if (node.literal) {
        item.reroutable = false;
        item.cut = null;
        item.hub = null;
      }
      if (item.finish && product && sum(item.a) > 0 && sum(finish) > 0) {
        const massRatio = sum(finish) / sum(item.a);
        const shift = finish.map((v) => v / massRatio);
        const changes = shift.some((u, k) => Math.abs(u - item.a[k]) > sum(item.a) * 1e-10);
        if (changes && Math.abs(massRatio - 1) > 1e-10) item.pivot = shift;
      }

      // Interpolate for animation only. Subsequent arithmetic always uses the exact result.
      item.at = (t) => {
        if (!item.finish) return null;
        if (t <= 0) return item.a;
        if (t >= 1) return finish;
        if (item.pivot)
          return t <= 0.5 ? lerp(item.a, item.pivot, 2 * t) : lerp(item.pivot, finish, 2 * t - 1);
        const { cut, hub } = item;
        if (cut === null) return lerp(item.a, finish, t);
        if (t === cut) return hub;
        return t < cut ? lerp(item.a, hub, t / cut) : lerp(hub, finish, (t - cut) / (1 - cut));
      };
      steps.push(item);
      return info.out && node.neg ? swap(info.out) : info.out;
    }
    walk(tree);
    return steps;
  }

  return {
    parse,
    evaluate,
    signed,
    calc,
    exactZ,
    net,
    ratio,
    fmt,
    sign,
    triple,
    sum,
    complex,
    none,
    show,
    sym,
  };
})();
if (typeof module !== "undefined" && module.exports) module.exports = PleccativeArithmetic;

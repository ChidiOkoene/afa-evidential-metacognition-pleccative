// Controls, SVG projections and playback. See arithmetic.js for the two sets of rules.
(() => {
  "use strict";
  const {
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
  } = PleccativeArithmetic;
  const root = document.getElementById("pleccative-four");
  // Only the shared launch URL tries the primary. The plain URL and local files
  // always run the standalone player, even during a complete primary outage.
  if (location.protocol === "https:" && new URLSearchParams(location.search).has("launch")) {
    const origin = "https://pleccative-four-operations.amusedgala3.chatgpt.site";
    const status = document.getElementById("opening");
    const frame = document.createElement("iframe");
    frame.title = "Pleccative Expression Player";
    frame.referrerPolicy = "no-referrer";
    frame.height = "740";
    frame.style.visibility = "hidden";
    root.hidden = true;
    status.hidden = false;
    let ready = false;
    function fallback() {
      if (!ready) location.replace(new URL("./", location.href).href);
    }
    const deadline = setTimeout(fallback, 9000);
    window.addEventListener("message", (event) => {
      if (event.origin !== origin || event.source !== frame.contentWindow) return;
      const { type, height } = event.data || {};
      if (type === "pleccative-unavailable") return fallback();
      if (type !== "pleccative-ready" || !Number.isInteger(height) || height < 1 || height > 11000) return;
      clearTimeout(deadline);
      ready = true;
      frame.height = String(height);
      frame.style.visibility = "visible";
      status.hidden = true;
    });
    frame.src = origin + "/";
    document.getElementById("primary").append(frame);
    return;
  }
  const get = (k) => root.querySelector("#pf-" + k),
    put = (k, v) => (get(k).textContent = v);
  const colors = ["var(--pos)", "var(--neg)", "var(--ple)"],
    ink = "var(--foreground)",
    quiet = "var(--muted-foreground)",
    live = "var(--live)",
    amber = "var(--hub)",
    grid = "var(--guide)",
    bg = "var(--background)";

  const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1]];
  const blend = (a, b, t) => add(a, [b[0] - a[0], b[1] - a[1]], t);
  function draw(id, height, alt) {
    const node = get(id),
      width = node.getBoundingClientRect().width;
    node.setAttribute("height", height);
    node.setAttribute("aria-label", alt);
    let s = "";
    const line = (a, b, c = grid, w = 1, dash = "", op = 1) => {
      s +=
        '<line x1="' +
        a[0] +
        '" y1="' +
        a[1] +
        '" x2="' +
        b[0] +
        '" y2="' +
        b[1] +
        '" stroke="' +
        c +
        '" stroke-width="' +
        w +
        '" opacity="' +
        op +
        '" stroke-dasharray="' +
        (dash || "none") +
        '" stroke-linecap="round"/>';
    };
    const circle = (a, r, fill = "none", c = "none", w = 1) => {
      s +=
        '<circle cx="' +
        a[0] +
        '" cy="' +
        a[1] +
        '" r="' +
        r +
        '" fill="' +
        fill +
        '" stroke="' +
        c +
        '" stroke-width="' +
        w +
        '"/>';
    };
    const poly = (ps, c, opacity = 1, edge = "none", w = 1) => {
      s +=
        '<polygon points="' +
        ps.join(" ") +
        '" fill="' +
        c +
        '" fill-opacity="' +
        opacity +
        '" stroke="' +
        edge +
        '" stroke-linejoin="round" stroke-width="' +
        w +
        '"/>';
    };
    const text = (a, str, c = quiet, anc = "middle") => {
      s +=
        '<text x="' +
        a[0] +
        '" y="' +
        a[1] +
        '" text-anchor="' +
        anc +
        '" fill="' +
        c +
        '" font-weight="500">' +
        str +
        "</text>";
    };
    function arrow(a, b, c, thickness = 2) {
      const t = Math.atan2(b[1] - a[1], b[0] - a[0]),
        u = Math.cos(t),
        v = Math.sin(t);
      line(a, add(b, [-5 * u, -5 * v]), c, thickness);
      poly(
        [
          b,
          add(b, [-9 * u + 3.6 * v, -9 * v - 3.6 * u]),
          add(b, [-9 * u - 3.6 * v, -9 * v + 3.6 * u]),
        ],
        c,
      );
    }
    function mark(a, ghost = false) {
      const r = ghost ? 8 : 7;
      const points = [
        [0, -r],
        [r, 0],
        [0, r],
        [-r, 0],
      ].map((q) => add(a, q));
      poly(points, ghost ? "none" : live, 1, bg, ghost ? 4 : 2);
      if (ghost) poly(points, "none", 1, ink, 1.8);
    }
    function tri(ps, col) {
      poly(ps, col, 0.055);
      for (let i = 0; i < 3; i++) {
        const a = ps[i],
          b = ps[(i + 1) % 3],
          c = ps[(i + 2) % 3];
        for (let j = 1; j < 6; j++) line(blend(a, b, j / 6), blend(a, c, j / 6));
        line(a, b, col, 1.25, "", 0.65);
      }
    }
    function finish() {
      node.innerHTML = s;
    }
    return { width, line, poly, circle, text, arrow, mark, tri, finish };
  }

  let expression = "|2 × |3",
    tree,
    mode = "retain",
    routes = [],
    raw = [],
    cancelled = [],
    steps = [],
    index = 0,
    t = 0;
  let running = false,
    frame = 0,
    last = 0,
    hold = 0,
    pauses = false;
  const here = () => steps[index];
  const near = (x, y) => Math.abs(x - y) < 1e-10;
  const inHub = (q) => q.cut !== null && near(t, q.cut);
  const isLast = () => index === steps.length - 1;
  function trail(g, project, normalized, X, q) {
    function coord(v) {
      return v && (!normalized || sum(v) > 0) ? project(v) : null;
    }
    const a = coord(q.a),
      end = coord(q.finish),
      h = coord(q.hub || q.pivot),
      now = coord(X);
    function path(u, v, past) {
      if (!u || !v || Math.hypot(u[0] - v[0], u[1] - v[1]) < 0.1) return;
      if (past) g.line(u, v, bg, 5);
      g.line(u, v, past ? live : quiet, past ? 3 : 1.75, past ? "" : "4 4", 0.92);
    }
    if (h && t < (q.pivot ? 0.5 : q.cut)) {
      path(a, now, true);
      path(now, h, false);
      path(h, end, false);
    } else if (h) {
      path(a, h, true);
      path(h, now, true);
      path(now, end, false);
    } else {
      path(a, now, true);
      path(now, end, false);
    }
    if (a) g.circle(a, 4.3, bg, ink, 1.5);
    if (h && !q.pivot) g.circle(h, inHub(q) ? 10 : 5, bg, amber, 2);
    if (end && t !== 1) g.mark(end, true);
    if (now) g.mark(now);
  }
  function axisLine(X, q) {
    const m =
      Math.max(
        ...steps
          .filter((item) => item.finish)
          .flatMap((item) => [
            Math.abs(signed(item.a)),
            Math.abs(signed(item.finish)),
            Math.abs(signed(item.pivot || none())),
          ]),
      ) || 1;
    const g = draw("axis", 44, "Signed readout " + sign(signed(X)));
    const mid = g.width / 2,
      pad = 40;
    const pos = (v) => [mid + ((mid - pad) * signed(v)) / m, 14];
    g.line([pad, 14], [g.width - pad, 14], grid, 3);
    for (let i = -4; i <= 4; i++)
      g.line([mid + (i * (mid - pad)) / 4, 10], [mid + (i * (mid - pad)) / 4, 18], grid, 1.3);
    g.line([mid, 4], [mid, 23], amber, 2);
    g.text([pad, 39], sign(-m), colors[1]);
    g.text([mid, 39], "0", amber);
    g.text([g.width - pad, 39], sign(m), colors[0]);
    trail(g, pos, false, X, q);
    g.finish();
  }

  function diagrams(X, q) {
    axisLine(X, q);
    const total = sum(X),
      z = calc(X);
    const h =
      root.clientWidth < 450
        ? 158
        : root.clientWidth < 680
          ? 192
          : root.clientWidth < 765
            ? 217
            : 246;
    function branch(isComplex) {
      const g = draw(
        isComplex ? "cyclic" : "simplex",
        h,
        !total
          ? "Undefined at total zero"
          : isComplex
            ? "Normalized complex value " + complex(z.map((v) => v / total))
            : "Belief, disbelief, uncertainty " + triple(X.map((v) => v / total)),
      );
      const small = g.width < 215;
      const cx = g.width / 2,
        r = Math.min((h - 48) / 1.733, (g.width - (small ? 32 : 68)) / 2),
        a = r * 0.8660254;
      const mid = [cx, h * 0.5],
        topY = (h - 2 * a) / 2;
      const ps = isComplex
        ? [
            [cx + r, mid[1]],
            [cx - r / 2, mid[1] + a],
            [cx - r / 2, mid[1] - a],
          ]
        : [
            [cx + r, h - topY],
            [cx - r, h - topY],
            [cx, topY],
          ];
      const center = isComplex ? mid : [cx, topY + (4 * a) / 3],
        base = blend(ps[0], ps[1], 0.5);
      function project(arr) {
        let point = [0, 0];
        const T = sum(arr);
        for (let i = 0; i < 3; i++) point = add(point, ps[i], arr[i] / T);
        return point;
      }
      if (isComplex) {
        const radius = Math.min((h - 29) / 2, (g.width - (small ? 42 : 60)) / 2);
        ps[0] = [cx + radius, h / 2];
        ps[1] = [cx - radius / 2, h / 2 + (radius * Math.sqrt(3)) / 2];
        ps[2] = [cx - radius / 2, h / 2 - (radius * Math.sqrt(3)) / 2];
        g.circle(center, radius, "none", grid, 1.5);
        g.tri(ps, colors[0]);
        ps.forEach((v, i) => g.arrow(center, v, colors[i], 2.6));
        g.line(blend(ps[0], ps[1], 0.5), ps[2], amber, 2.1, "4 4", 0.9);
        g.text(add(ps[0], [14, 4]), "1", colors[0]);
        g.text(add(ps[1], [-12, 9]), "ω²", colors[1], "end");
        g.text(add(ps[2], [-12, -2]), "ω", colors[2], "end");
      } else {
        g.tri(ps, colors[2]);
        g.line(ps[2], base, amber, 2.6);
        ps.forEach((v, i) => g.circle(v, 4, colors[i]));
        g.text(add(ps[2], [0, -12]), "Uncertainty", colors[2]);
        g.text(add(ps[1], [0, 19]), "Disbelief", colors[1], small ? "start" : "middle");
        g.text(add(ps[0], [0, 19]), "Belief", colors[0], small ? "end" : "middle");
      }
      g.circle(center, 5, bg, ink, 1.3);
      g.circle(center, 1.8, ink);
      const pt = total ? project(X) : null;
      if (pt) {
        if (isComplex) g.line(center, pt, live, 1.6, "", 0.6);
        else if (signed(X)) g.line([cx, pt[1]], pt, live, 1.7, "3 3");
      }
      trail(g, project, true, X, q);
      g.finish();
    }
    branch(true);
    branch(false);
    const g = draw(
      "space",
      h,
      "Three-dimensional state " + triple(X) + ", signed value " + sign(signed(X)),
    );
    const scale = Math.min((g.width - 46) / 1.73, (h - 50) / 1.61);
    const origin = [g.width / 2 - scale * 0.105, (h + scale * 0.23) / 2 + 1];
    const axis = [
      [scale * 0.94, scale * 0.23],
      [-scale * 0.64, scale * 0.46],
      [0, -scale * 0.92],
    ];
    const bound =
      Math.max(
        ...steps
          .filter((item) => item.finish)
          .flatMap((item) => [...item.a, ...item.finish, ...(item.hub || item.pivot || [])]),
      ) || 1;
    const xyz = (a) => a.reduce((point, v, i) => add(point, axis[i], v / bound), origin);
    const v = (p, n, l) => xyz([p * bound, n * bound, l * bound]);
    function face(i, j, c) {
      const a = add(origin, axis[i]),
        b = add(origin, axis[j]),
        d = add(a, axis[j]);
      g.poly([origin, a, d, b], c, 0.045);
      for (let k = 1; k <= 4; k++) {
        g.line(blend(origin, a, k / 4), blend(b, d, k / 4));
        g.line(blend(origin, b, k / 4), blend(a, d, k / 4));
      }
    }
    face(0, 1, ink);
    face(0, 2, colors[0]);
    face(1, 2, colors[1]);
    const top = v(1, 1, 1),
      bottom = v(1, 1, 0);
    g.poly([origin, bottom, top, v(0, 0, 1)], amber, 0.19, amber, 1);
    g.line(origin, top, ink, 1.3, "2 4");
    [v(0, 1, 1), v(1, 0, 1), bottom].forEach((t) => g.line(t, top, grid, 1.3, "4 4"));
    const position = xyz(X),
      endpoints = axis.map((a) => add(origin, a, 1.11));
    axis.forEach((a, i) => {
      g.arrow(origin, endpoints[i], colors[i], 2);
      g.line(origin, add(origin, a, X[i] / bound), colors[i], 4);
      g.text(
        add(
          endpoints[i],
          [
            [10, 5],
            [-10, 6],
            [12, 3],
          ][i],
        ),
        ["p", "n", "ℓ"][i],
        colors[i],
      );
      if (X[i]) g.line(position, add(position, a, -X[i] / bound), colors[i], 1.7, "4 3", 0.9);
    });
    const foot = xyz([X[0], X[1], 0]);
    for (let i = 0; i < 2; i++)
      g.line(add(origin, axis[i], X[i] / bound), foot, quiet, 1, "2 3", 0.65);
    g.circle(origin, 3, ink);
    trail(g, xyz, false, X, q);
    g.finish();
  }

  function projected(q) {
    if (q.zOnly) return complex(q.zOnly);
    return q.out ? complex(exactZ(q.out)) : "—";
  }
  function build() {
    raw = evaluate(tree, "retain", []);
    cancelled = evaluate(tree, "cancel", []);
    steps = evaluate(tree, mode, routes);
    get("mode").value = mode;
    get("hold").checked = pauses;
    const rows = get("rows");
    rows.replaceChildren();
    function cell(parent, value) {
      const c = document.createElement("div");
      c.textContent = value;
      c.setAttribute("role", "cell");
      parent.append(c);
    }
    raw.forEach((v, i) => {
      const row = document.createElement("div");
      row.className = "ex-row";
      row.setAttribute("role", "row");
      cell(row, i + 1 + ". " + v.label);
      cell(row, v.finish ? triple(v.finish) : v.short);
      cell(row, projected(v));
      cell(row, cancelled[i].finish ? show(cancelled[i].finish) : cancelled[i].short);
      rows.append(row);
    });
    const a = raw.at(-1),
      b = cancelled.at(-1);
    put(
      "difference",
      (a.out ? "Signed readout " + sign(ratio(net(a.out), a.out.d)) : "3D · " + a.short) +
        "   ·   Tripod " +
        show(b.finish) +
        "   ·   Cyclic value " +
        projected(a),
    );
    put(
      "note",
      steps.some((q) => q.chosen >= 0)
        ? "Route overrides affect playback only"
        : "Cyclic values use the 3D rule",
    );
    updateStep();
  }
  function updateStep() {
    const q = here(),
      trip = mode === "cancel",
      repr = trip ? show : triple;
    Array.from(get("rows").children).forEach((row, i) =>
      row.classList.toggle("ex-step", i === index),
    );
    put("current", "Step " + (index + 1) + " of " + steps.length + " · " + q.label);
    put(
      "operands",
      !q.a || !q.b
        ? ""
        : q.literal
          ? repr(q.finish)
          : repr(q.a) + "  " + sym[q.op] + "  " + repr(q.b),
    );
    get("routes").hidden = !q.reroutable;
    get("holdlabel").hidden = !!q.product || !!q.problem;
    for (const key of ["plots", "axis", "key"]) get(key).toggleAttribute("hidden", !!q.problem);
    get("problem").hidden = !q.problem;
    put(
      "problem",
      q.problem
        ? q.problem +
            (q.zOnly
              ? " Complex quotient " + complex(q.zOnly) + "."
              : q.zUndefined
                ? " Complex division is undefined."
                : "")
        : "",
    );
    let desc = q.problem
      ? "No state to normalize"
      : q.kind ||
        (q.cut === null
          ? q.literal
            ? "Single term"
            : trip
              ? "One surviving arm"
              : "Componentwise addition"
          : (trip ? "Tripod hub " : "Signed zero ") + triple(q.hub));
    if (q.op === "-" && !q.problem) desc = "− swaps + and − and preserves | · " + desc;
    put(
      "itinerary",
      desc +
        (q.reroutable
          ? " · " + fmt(q.remainder) + " remaining"
          : q.cut === 1
            ? " · exact arrival"
            : ""),
    );
    for (const [k, i] of [
      ["auto", -1],
      ["r0", 0],
      ["r1", 1],
      ["r2", 2],
    ])
      get(k).setAttribute("aria-pressed", String(q.chosen === i));
    get("time").max = 1000;
  }
  function render() {
    const q = here(),
      X = q.at(t);
    const completed = t === 1 && isLast(),
      hereZero = inHub(q);
    const stage = q.problem
      ? q.short
      : completed
        ? "Resolved"
        : hereZero && q.cut > 0
          ? "At Indicative Zero"
          : t === 1
            ? "Step complete"
            : !t
              ? "Start of step"
              : q.product
                ? q.pivot
                  ? t < 0.5
                    ? "Direction preview"
                    : "Scaling magnitude"
                  : q.op === "/"
                    ? "Quotient preview"
                    : "Product preview"
                : q.cut !== null && t < q.cut
                  ? "Approaching zero"
                  : q.cut !== null
                    ? "Routing from zero"
                    : "Combining terms";
    const routed = steps.some((v, i) => i <= index && v.chosen >= 0);
    put("stage", stage);
    put("percent", Math.round(100 * t) + "%");
    put("play", running ? "Pause" : completed ? "Replay" : t || index ? "Resume" : "Play");
    get("restart").disabled = !index && !t && !running;
    get("next").disabled = completed;
    get("prev").disabled = !index && !t;
    get("time").value = Math.round(t * 1000);
    get("time").setAttribute(
      "aria-valuetext",
      "Step " + (index + 1) + ", " + Math.round(100 * t) + " percent. " + stage,
    );
    if (!X) {
      put("result", "→ " + q.short);
      if (!running || t === 1) put("announcement", get("problem").textContent);
      return;
    }
    const s = t === 1 ? ratio(net(q.out), q.out.d) : signed(X),
      T = sum(X),
      z = t === 1 ? exactZ(q.out) : calc(X);
    const repr = mode === "cancel" && X.filter((x) => x > 0).length < 2 ? show(X) : triple(X);
    put(
      "result",
      (t === 1 ? "→ " : hereZero ? "Hub  " : t ? (q.product ? "Preview  " : "Now  ") : "Start  ") +
        repr +
        (routed ? " · routed" : ""),
    );
    put("coords", "(p, n, ℓ)  " + triple(X));
    put("s", "Signed value  " + sign(s));
    put("t", "Total magnitude  " + fmt(T));
    put("z", "z = " + complex(z));
    put("zn", T ? "z / T = " + complex(z.map((q) => q / T)) : "Normalization undefined");
    put(
      "bdu",
      T
        ? ["b", "d", "u"].map((k, i) => k + " " + fmt(X[i] / T, 3)).join("  ·  ")
        : "No evidence mass",
    );
    put("diff", T ? "Signed proportion  " + sign(s / T, 3) : "Normalization undefined");
    if (!running || hereZero || t === 1)
      put(
        "announcement",
        stage + ". " + repr + ". Signed value " + sign(s) + ". Complex value " + complex(z),
      );
    diagrams(X, q);
  }
  function pick(idx, progress) {
    index = idx;
    t = progress;
    updateStep();
    render();
  }
  function stop() {
    running = false;
    cancelAnimationFrame(frame);
    frame = 0;
    last = 0;
    hold = 0;
  }
  function rest() {
    stop();
    render();
  }
  function tick(now) {
    if (!running) return;
    const dt = last ? Math.min(80, now - last) : 0;
    last = now;
    const q = here();
    if (hold > 0) hold -= dt;
    else if (t === 1) {
      if (isLast()) {
        rest();
        return;
      }
      pick(index + 1, 0);
      hold = 430;
    } else {
      const split = q.reroutable && q.cut > 0;
      const before = split && t < q.cut;
      const target = before ? q.cut : 1;
      const len = split ? (before ? q.cut : 1 - q.cut) : 1;
      const duration = q.problem ? 700 : q.literal ? 1000 : split ? 1900 : q.pivot ? 3100 : 2200;
      t = Math.min(target, t + (dt * len) / duration);
      if (near(t, target)) t = target;
      if (t === target) {
        if ((inHub(q) && pauses) || (t === 1 && isLast())) {
          rest();
          return;
        }
        hold = before ? 1050 : 850;
      }
      render();
    }
    frame = requestAnimationFrame(tick);
  }
  function play() {
    stop();
    if (isLast() && t === 1) pick(0, 0);
    running = true;
    render();
    frame = requestAnimationFrame(tick);
  }
  function message(error) {
    get("error").hidden = !error;
    put("error", error || "");
    get("input").setAttribute("aria-invalid", String(!!error));
  }
  function submit(value) {
    stop();
    try {
      const nextTree = parse(value);
      expression = value.trim();
      tree = nextTree;
      index = 0;
      t = 0;
      routes = [];
      get("input").value = expression;
      message("");
      build();
      play();
    } catch (e) {
      message(e.message);
      render();
      get("input").focus();
    }
  }
  get("run").onclick = () => submit(get("input").value);
  get("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing) {
      e.preventDefault();
      submit(e.target.value);
    }
  });
  get("input").addEventListener("input", () => {
    message("");
    if (running) {
      stop();
      render();
    }
  });
  get("samples").addEventListener("click", (e) => {
    if (e.target.tagName === "BUTTON") submit(e.target.textContent);
  });
  get("play").onclick = () => {
    if (get("input").value.trim() !== expression) return submit(get("input").value);
    if (running) rest();
    else play();
  };
  get("restart").onclick = () => {
    stop();
    pick(0, 0);
  };
  function jump(forward) {
    stop();
    const q = here(),
      cut = q.pivot ? 0.5 : q.cut;
    if (forward) {
      if (t === 1) {
        if (!isLast()) pick(index + 1, 0);
      } else pick(index, cut !== null && cut > t ? cut : 1);
    } else {
      if (!t) {
        if (index > 0) pick(index - 1, 1);
      } else pick(index, cut !== null && cut < t ? cut : 0);
    }
  }
  get("prev").onclick = () => jump(false);
  get("next").onclick = () => jump(true);
  get("time").oninput = (e) => {
    stop();
    const q = here(),
      fraction = e.target.valueAsNumber / 1000;
    t =
      q.reroutable && fraction > 0 && fraction < 1 && Math.abs(q.cut - fraction) < 0.00051
        ? q.cut
        : fraction;
    render();
  };

  get("hold").onchange = (e) => {
    pauses = e.target.checked;
  };
  get("mode").onchange = (e) => {
    const active = running;
    stop();
    mode = e.target.value;
    routes = [];
    build();
    render();
    if (active) play();
  };
  function reroute(i) {
    const q = here();
    if (!q.reroutable) return;
    const at = t >= q.cut,
      active = running;
    stop();
    routes = routes.slice(0, index);
    routes[index] = i;
    if (at) t = q.cut;
    build();
    render();
    if (active || at) play();
  }
  get("auto").onclick = () => reroute(-1);
  for (const i of [0, 1, 2]) get("r" + i).onclick = () => reroute(i);
  tree = parse(expression);
  const example = document.getElementById("try-hub");
  example.hidden = false;
  example.onclick = () => {
    mode = "retain";
    pauses = true;
    submit("−4 + 8");
    root.scrollIntoView({ block: "start" });
  };
  build();
  render();
  let previousWidth = root.clientWidth;
  new ResizeObserver(() => {
    if (previousWidth !== root.clientWidth) {
      previousWidth = root.clientWidth;
      render();
    }
  }).observe(root);
})();

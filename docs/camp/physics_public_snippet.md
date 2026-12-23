# Physicist Contribution — Medium & X Article Blocks

## 1. Why Physics Rejects a 1D "Neutral Sign" (and Where 120° Actually Lives)
In physics, "neutral" is never a third sign sitting on the same 1D line as `+` and `−`. It shows up in two completely different ways:
- **A gauge reference (circuits):** Voltage only has meaning as a difference ($\Delta V$). Your wall outlet's neutral wire is just pinned to Earth's reference potential—it still carries full return current. Its exact physical dual is tri-state `Z` (an open circuit), which clamps *current* to zero and leaves voltage floating.
- **A zero-charge subspace (electromagnetism):** Net charge $Q = 0$ isn't a single dot. Neutrons, photons, hydrogen atoms, and electric dipoles all have $Q = 0$, yet they are completely different physical objects separated by orthogonal degrees of freedom.

Real $120^\circ$ ("pleccative") symmetry *does* exist in nature—in 3-phase AC power, in quark color charge ($SU(3)$), and in soap films that are forced by minimum surface energy to meet at $120^\circ$ triple junctions. But notice the catch: $120^\circ$ only stabilizes in **2D** as three energy valleys around a triple point ($V(z) = -\alpha|z|^2 + \beta|z|^4 - \gamma\operatorname{Re}(z^3)$), never as three stiff 1D wires.

## 2. Turning Zero from a Passive Dot into a Scattering Hub
On a 1D line, `0` doesn't need to know where you're going because there's only one way through. Add a third branch and `0` becomes a **scattering junction**—the exact problem physicists solve with **3-port microwave circulators** (where `0` has built-in spin/chirality, rotating $+ \to - \to \mid \to +$) and **unitary 3-port quantum splitters** (which split an incoming state into a cyclical superposition across all three arms so it can explore *without* pre-declaring a destination, then project an expectation value $\langle \hat{O} \rangle \in \mathbb{R}$ back onto the 1D real line).

## 3. The Phase Boundary That Killed "Monitor Collapse"
In our prototype, the single cleanest empirical result is a textbook statistical-physics **phase boundary**. Under stationary observation noise $p$, two consecutive samples disagree at rate $2p(1-p)$. Set a CUSUM conflict detector's drift $\delta$ below $2p(1-p)$ and you get **monitor collapse** (runaway false alarms); set $\delta > 2p(1-p)$ and false alarms collapse to **0.00 per 300 steps** across $p = 0.10\text{–}0.20$ while still catching genuine hidden rule flips in 12–17 steps.

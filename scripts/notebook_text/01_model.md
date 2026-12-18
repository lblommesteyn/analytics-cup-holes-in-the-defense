## 1. The model

**Who gets there first.** For every player and every square foot of the offensive half court I estimate an arrival time. The player keeps his current velocity through a 0.2 s reaction time, then accelerates toward the spot at up to 20 ft/s² with a top speed of 20 ft/s. Both limits come from the tracking itself, at the 99th and 99.9th percentiles. A player running the wrong way has to stop first. Each arrival time is Gaussian with variance

$$\sigma_i^2 = 0.15^2 + \left(\tfrac{\kappa_i\,\mathrm{predError}_i}{10\ \mathrm{ft/s}}\right)^2 + (0.1\,\mu_i)^2,$$

where `predError` is SkillCorner's stated position error, inflated by 1.5 for extrapolated players. The offense's control of a spot $q$ is $C_O(q,t)=P(\min_{i\in O}T_i<\min_{j\in D}T_j)$. Clark's recursion for the minimum of Gaussians gives it in closed form; on real frames it is within 0.016 of Monte Carlo.

**What the spot is worth.** $V(q)$ is the expected points of an open or lightly contested shot from $q$. It is fitted on the *other nine* games, kernel-smoothed and shrunk toward a parametric shape where shots are thin. The rim is worth about 1.35, mid-range 0.85, the corner three a bit over 1.

**Exploitable space.** $H(q,t)=C_O(q,t)\,V(q)$, and the scalar is

$$A(t)=\int \max\big(0,\,H(q,t)-0.5\big)\,dq\qquad(\mathrm{ft^2\cdot pts}).$$

Space within 5 ft of an attacker is an **open player**. Space more than 5 ft from every attacker is an **empty hole**: nobody is standing there, but an attacker who cut there would beat every defender to it. Fields are computed at 5 Hz on 76k live half-court frames. Two baselines run alongside throughout: Euclidean Voronoi (nearest body wins) and the same kinematic arrival times with no uncertainty.

The cell below builds the field from raw tracking for one frame, one second after a ball screen.

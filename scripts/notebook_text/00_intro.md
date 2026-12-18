# Holes in the Defense: who opens them, who leaves them, and who finds them

**SkillCorner × PySport Analytics Cup — Research Track (basketball, Liga ACB 2025-26 open tracking)**

Coaches talk about possessions as *advantage*. A screen puts a defender a step behind, help leaves a shooter, a rotation repairs the damage. The play-by-play only records how the possession ended. This notebook measures the advantage itself, every fifth of a second: how much valuable court space the offense can reach before the defense. It then asks three questions the measure makes possible:

* **Q1. Do passes find holes?** Read at the ball's destination, does the skip pass get the credit coaches give it?
* **Q2. Who leaves the holes, and why?** Is it the beaten on-ball defender, the helper, or the rotation nobody made?
* **Q3. Does openness convert?** Does the space a shooter had predict the make?

The first three sections validate the measure. It moves after every marked action the way coaching vocabulary says it should, where Voronoi and distance baselines do not, and it improves held-out prediction of the next three seconds. The rest answers the questions.

**The skip pass is rehabilitated.** Team space falls during a skip (−18; the defense uses the flight time), but the skip moves the ball to the *most open* place of any pass: +0.08 pts of openness over the passer, against +0.03 for short passes. It also produces the highest rate of assist opportunities (0.38, against 0.20-0.24). The skip spends team space and buys an open shooter. Both readings are true, and the field needs both.

Two cautions. By openness alone, passers find the most open teammate 24% of the time, which is no better than a random choice among four (25%). This says openness away from the ball isn't the same as *reachable* openness: a passing model has to price the lane and the flight. And the receiver's nearest-defender distance predicts the assist opportunity better than $O$ does (AUC 0.62 vs 0.54), with $O$ adding only a little on top (0.63). Openness is about the space a player commands, and an assist opportunity is mostly about the next 0.5 s.

## 7. Q2: Who leaves the holes, and why?

I tracked 15,795 holes: connected regions of $H>0.5$ more than 5 ft from every attacker, linked frame to frame. Each one is attributed to the defender nearest its birthplace one second earlier. That second is then classified, using SkillCorner's matchups and the ball:

* **on-ball defender beaten**: he was assigned to the handler;
* **switch**: his assignment changed;
* **help toward the ball**: he closed at least 3 ft on the ball;
* **outpaced**: he didn't move away, and the offense's movement took the space;
* **drifted away**: none of the above.

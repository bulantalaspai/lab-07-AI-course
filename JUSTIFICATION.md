# JUSTIFICATION — which route, and why

Every number below was printed by my notebook (run in Google Colab, top to bottom) and is also in
`results.json`. Each one comes with the shop it was measured on: the **lecture shop** (`ShopParams()`,
delivery fee K = 0) or the **fee shop** (`ShopParams(order_fixed_cost=200)`, K = 200 tenge). All
scores are tenge, under the lab's scoring rule (exact expected discounted return from a starting stock
of 5, endless shop, γ = 0.95). Regret is the optimum minus a route's score.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote the three functions the notebook asks for, with the
help declared in §6: `bellman_backup` (value iteration's one-step lookahead), `epsilon_greedy` (Q-learning's
choice) and `q_update` (Q-learning's update). Everything else was supplied unchanged: the shop, the model
`P` and `R`, the drivers `run_value_iteration` and `run_q_learning`, the order-up-to sweep, the scoring
rule `score_policy` and `compare_strategies`. The only value I chose is the fee, `FIXED_COST = 200`.
Q-learning's settings stayed at the defaults: α = 0.5, decaying as α / (1 + n / 50), and ε = 0.2.

**The checks.** Both checks passed. The notebook printed "check_bellman_backup: all three tests passed"
and "check_q_learning: all tests passed" in Part 2, and the last cell, which reruns both, reports
"nothing missing in the notebook itself".

- `check_bellman_backup` tests the backup with V = 0 (the result must be R), with a constant V (the result
  must be R + γ·V), and with an uneven V on five (stock, order) pairs. Those pairs are computed directly
  from the shop's day-by-day rules, so this also checks that I sum over the right axis of `P`.
- `check_q_learning` tests that ε = 0 picks the best legal order and that ε = 1 draws only legal orders
  spread over several values. It checks that ε = 0.2 picks the greedy order 80–93 % of the time, and that
  one update moves exactly one entry of Q, by the right amount.
- Neither check tests ties between orders, the backup on the fee shop, or whether the whole learning loop
  converges. Those are seen only in the results in §3.

**What was the same for all three routes.** All three ran on one shop at a time, with one γ (0.95) and
one scoring rule. The two routes that use randomness ran on the same ten seeds, 0–9. All of this is set
once in the notebook (`GAMMA`, `SEEDS = tuple(range(10))` in Part 1; `SHOP`, then
`SHOP_K = ShopParams(order_fixed_cost=FIXED_COST)` in Part 4b) and passed to `compare_strategies`. That
function runs all three routes and scores every policy with `score_policy`, so no route scores itself.

**What was not the same:**

- **Days.** Value iteration uses 0 days because it reads the model. In Parts 3 and 4b the sweep used
  33,000 simulated days (30 episodes of 100 days for each of the 11 levels) and Q-learning 100,000.
- **Part 4c budgets.** Part 4c gives both routes the same budget, but not exactly. The sweep needs at
  least 2,200 days, so for the 1,000- and 3,000-day budgets it used 2,200. For the larger budgets it
  used a little less than the budget (9,900, 29,700, 99,000).
- **Runs.** Value iteration is deterministic and runs once. The other two run ten times.
- **Policy class.** The sweep can only return an order-up-to rule. The other two can return any rule.

## 2. Why each route behaves as it does

**Order-up-to sweep: Monte Carlo search inside a restricted class of rules.**

- *Principle.* The sweep estimates each level's return by averaging simulated episodes and keeps the
  best. Its error has two parts: estimation error (noise in the averages, which shrinks with more
  episodes) and the limit of the class (the best order-up-to rule may not be the best rule, and more data
  cannot fix that).
- *What it led me to expect.* On the lecture shop the optimal policy is itself an order-up-to rule. Value
  iteration's policy is "order up to 4 when stock ≤ 3", which is order-up-to-4. So the sweep should reach
  the optimum, and it did: it picked level 4 for all ten seeds, scored 8,460.2 with sd 0.0, regret 0.0,
  using 33,000 days.
- *With the fee.* A fee charged on every delivery makes small, frequent orders expensive. The optimal
  policy on the fee shop orders in batches: "order up to 6 when stock ≤ 2". No order-up-to rule does this,
  because an order-up-to rule reorders after almost every sale. The table in 4a shows the limit directly:
  the best order-up-to level is 4 at every fee from 0 to 400, and its regret grows with the fee. On the
  fee shop the sweep scored 5,082.2, regret 983.3, sd 0.0.
- *Did 4c confirm that the floor is the class, not the data?* It did. The sweep's regret never fell below
  983.3 at any budget. At 30,000 and 100,000 days its mean and worst regret were both exactly 983.3. At
  the small budgets (2,200 and 9,900 days used) it was worse: mean 1,004.2, worst 1,192.5. With 2 or 9
  episodes per level, noise sometimes made it pick a worse level. More data removes that noise, but not
  the 983.3.
- *Where it stops applying.* When the optimal rule lies outside the class (any K > 0 here). When two
  levels are close and the noise is larger than their difference. And when there is no simulator: a
  simulator is itself a model of the shop, so without one the sweep must try every level on real days.

**Value iteration: the Bellman optimality backup is a contraction.**

- *Principle.* Each sweep shrinks the error of V by at least a factor γ = 0.95, whatever V starts from.
  V therefore converges to the unique optimal values, and the greedy policy of those values is optimal.
- *What it led me to expect.* Getting from values of thousands of tenge to the stopping tolerance of
  10⁻⁶ tenge at a factor of 0.95 per sweep should take hundreds of sweeps. The run on the lecture shop
  took 386 sweeps (25,476 backups, 0 days of experience). Under the lab's scoring rule no policy can score
  above it, and none did. On both shops value iteration defines the optimum: 8,460.2 on the lecture shop,
  6,065.5 on the fee shop (24,882 backups, 0 days).
- *Where it stops applying.* It needs the exact transition table `P` and rewards `R`. A real manager has
  at best an estimate of demand, and with a wrong model value iteration returns a policy that is optimal
  for the wrong shop: nothing in its output warns about this. Each sweep also touches every
  (stock, order, next stock) triple. That is cheap for 11 stock levels but grows quickly with several
  products, or with a delivery delay, which would force the units in transit into the state.

**Q-learning: the same Bellman equation, estimated from sampled days.**

- *Principle.* Q-learning replaces the expectation in the backup with one observed day. It converges to
  the optimal Q if every (stock, order) pair keeps being tried (ε > 0 ensures this) and the step sizes
  shrink slowly enough: their sum must be infinite and the sum of their squares finite. The default
  α / (1 + n / 50) meets both conditions. This guarantee is about the limit, not about any finite
  number of days.
- *What it led me to expect.* Regret should fall with days, noisily. In 4c (fee shop, 10 seeds) the
  mean regret fell from 641.8 at 1,000 days to 351.4 at 3,000, 204.6 at 10,000 and 46.2 at 30,000. On the
  lecture shop, one run with seed 0 and 100,000 days reached regret 0.0; over ten seeds the mean regret
  was 39.2 (sd 41.5).
- *More days were not always better.* At 100,000 days the mean regret was 86.2, higher than the 46.2 at
  30,000. The difference (86.2 − 46.2 = 40.0) is smaller than the spread at 100,000 days (sd 108.2), so
  it is not a finding. A plausible reason: the final policy is the greedy policy of a noisy Q table, and
  when two orders are almost equally good, noise can flip which one wins. My runs do not test this
  explanation.
- *Where it stops applying.* With few days (at 1,000 days the worst of ten runs had regret 1,424.8).
  With demand that changes over time: the step size decays towards zero, so the learner stops following
  changes. With large state spaces, because the table has one entry per (stock, order). And on a real
  shop, where every exploratory order (20 % of days with ε = 0.2) costs real money.

## 3. What was measured

**Conditions.** I ran the notebook in Google Colab, top to bottom, unmodified except for the fee. The
code and the seeds are in the notebook, so the scores and regrets can be reproduced exactly from it. One
sign of this: the Q-learning regret at 100,000 days on the fee shop is 86.2 both in Part 4b and in Part 4c,
which run separately on the same seeds. The sec/run columns are one Colab run each and are only
indicative.

- Scoring rule: `score_policy`, exact, no simulation noise; γ = 0.95, starting stock 5, endless shop.
- Seeds: 0–9 for the sweep and for Q-learning. Value iteration runs once.
- Budgets in Parts 3 and 4b: the sweep 30 episodes per level (33,000 days), Q-learning 100,000 days.
- Q-learning settings: α = 0.5 decaying as α / (1 + n / 50), ε = 0.2 (defaults, not changed).

**Lecture shop, K = 0** (Part 3; optimum 8,460.2):

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 0.66 |
| value iteration | 1 | 8,460.2 | — | — | — | 0.0 | 0 | 25,476 | 0.02 |
| Q-learning | 10 | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 5.02 |

**Fee shop, K = 200** (Part 4b; optimum 6,065.5):

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---|---|---|---|---|---|---|---|---|
| order-up-to sweep | 10 | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 33,000 | 0 | 0.63 |
| value iteration | 1 | 6,065.5 | — | — | — | 0.0 | 0 | 24,882 | 0.02 |
| Q-learning | 10 | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 100,000 | 100,000 | 5.10 |

**Same budget of days, fee shop K = 200** (Part 4c; regret in tenge over seeds 0–9):

| budget (days) | Q-learning mean | Q-learning sd | Q-learning worst | sweep days used | sweep mean | sweep worst |
|---|---|---|---|---|---|---|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 99,000 | 983.3 | 983.3 |

The notebook's summary line: Q-learning's mean regret is below the sweep's at every budget tested.

**Why K = 200.** 200 tenge is the margin on one unit (price 500 − unit cost 300). A delivery then costs
as much as the profit on one unit, which is a meaningful fee for a shop that sells about 2.48 units a day
on average. Table 4a shows that at this fee the best order-up-to rule loses clearly: regret 983.3. At
K = 50 it loses only 54.3, and at K = 100 it loses 352.1. At K = 200 the sweep's regret (983.3) is many
times larger than the spread of Q-learning's scores across seeds (sd 108.2), so the difference between
the routes is far larger than the noise. The optimal policy also changes form there: "order up to 6 when
stock ≤ 2", a batch-ordering rule.

**Why regret and not the score.** The two shops have different optima (8,460.2 and 6,065.5), so raw
scores cannot be compared across shops. Regret puts both on the same zero: the distance from the best
possible policy. With a fee, scores can also fall below zero, where a percentage would mean nothing.

**Why the same seeds for every route.** With the same seeds, a difference between routes comes from the
route, not from one route meeting luckier demand. Ten seeds also give the spread (sd, min, max), which
tells how far a single run can be trusted. A difference smaller than that spread is not yet a finding.

## 4. The choice, and what would reverse it

**Manager A knows the demand distribution, and therefore `P` and `R`: use value iteration.** On the fee
shop it reaches the optimum, 6,065.5, with 0 days of experience, 24,882 backups and about 0.02 s per run
in Colab. Against the alternatives:

- It beats the sweep by 983.3 tenge, even though the sweep used 33,000 simulated days.
- It beats Q-learning by 86.2 tenge on average after 100,000 days. The worst of ten Q-learning runs
  (Part 4c) was 373.9 below the optimum.
- On the lecture shop it ties the sweep at 8,460.2 and beats Q-learning's mean by 39.2.

The sweep is never the better choice for this manager. Whoever can build the simulator the sweep needs
already has the model, and with the model value iteration is exact and costs no days.

**Manager B has only real days: of the two routes measured, use Q-learning, but be clear about what it
costs.** On the fee shop:

- Q-learning's mean regret is below the sweep's at every budget: 641.8 against 1,004.2 at 1,000 days, and
  46.2 against 983.3 at 30,000.
- From 3,000 days on, its worst run is also better than the sweep's worst: 747.6 against 1,192.5.
- The sweep cannot get below 983.3 however many days it gets, because the optimal rule is not an
  order-up-to rule.

Two things temper this:

- **Risk at small budgets.** At 1,000 days, about 2.7 years of a real shop, Q-learning is better on
  average but riskier. Its worst run (regret 1,424.8) is worse than the sweep's worst (1,192.5), even
  though the sweep used 2,200 days there, more than twice the budget.
- **Real days are expensive.** The scores measure only the final policy, not the money lost while
  learning, including the 20 % of days on which Q-learning orders at random. The budget with the best
  measured mean, 30,000 days, is not a real option. 100,000 days is about 274 years.

**What would reverse the recommendation:**

- **No fee, or a small one.** On the lecture shop the sweep reached regret 0.0 (sd 0.0) with 33,000
  days, while Q-learning had 39.2 (sd 41.5) after 100,000 days. There the sweep is as good as the optimum,
  cheaper and simpler. Table 4a shows the best order-up-to rule losing only 54.3 at K = 50. I did not run
  Q-learning at K = 50, so I cannot say which route wins there.
- **A manager who must avoid the worst outcome with about 1,000 days.** In my runs the sweep's worst
  case (1,192.5) beat Q-learning's (1,424.8) at that budget.
- **A doubtful model.** If manager A's demand distribution is only a rough estimate, value iteration's
  "exact optimum" is exact for the wrong shop. Its advantage is then no longer measured by these numbers.
- **Computing time does not decide anything here.** Every route ran in seconds per run in Colab (0.02,
  0.63 and 5.10 s on the fee shop).

## 5. What this comparison cannot settle

**What the numbers do not cover:**

- One shop family with one demand distribution, one γ (0.95) and one starting stock (5).
- Only two fees compared across all three routes (0 and 200). Table 4a covers other fees for value
  iteration and the best order-up-to rule only.
- Ten seeds.
- Q-learning's α, half-life and ε were left at their defaults and not varied. A different setting
  could change its regret at every budget.
- The score measures the final policy only. Nothing here measures the money lost while the routes
  explore, which is what a real manager pays.
- The shop's own simplifications: no delivery delay, lost sales, demand that does not change over time,
  and an invented shop rather than a real one.

**Differences smaller than the spread between seeds:**

- Q-learning at 30,000 against 100,000 days (46.2 against 86.2, sd 108.2 at 100,000).
- On the lecture shop, Q-learning's mean regret of 39.2 is about one sd (41.5). The sweep's advantage
  there rests on its exact regret of 0.0, not on a large gap.
- In 4c the comparison is not fully equal at the two smallest budgets, where the sweep used 2,200 days.

**How solid the ranking is.** On the fee shop the order value iteration > Q-learning > sweep is clear:
even Q-learning's worst run at 100,000 days (regret 373.9) is far below the sweep's 983.3. The order
between Q-learning and the sweep at about 1,000 days depends on whether one looks at the mean or the
worst case. The recommendation for manager B is therefore the weaker claim. It holds for mean regret
at every budget tested, and for the worst case only from 3,000 days.

**What I would run next:**

- More seeds, to tighten Q-learning's means.
- Q-learning at more fees (50, 100, 300).
- Q-learning with other values of ε, α and the half-life.
- A measure of the money earned *during* learning, not only by the final policy.
- A model-based route for manager B: estimate the demand distribution from the observed days, then run
  value iteration on that estimate. If it worked with a few hundred days, it would beat both measured
  routes for manager B. It was not part of this lab, and I make no claim about it.

## 6. AI-use declaration

I used Claude (Anthropic) in two ways.

Claude in the chat app: to understand the task and the three routes in plain terms, to plan the steps, to choose the fee K from the table in Part 4a, and to explain the principles behind each route (contraction of the Bellman backup, the step-size conditions of Q-learning, why the score ignores the cost of learning).

Claude Code in VS Code: it formatted DECOMPOSITION.md from my own notes on how to split the task; it wrote the three functions (bellman_backup, epsilon_greedy, q_update) and explained each line to me; it committed and pushed the files; and it drafted this JUSTIFICATION.md from the numbers in my results.json, which I then read, checked and edited.

I ran the notebook myself in Google Colab, top to bottom, and chose K = 200. Every number in this document was printed by my own notebook run, and a script checked them against results.json. The co-author line in my commits records the same AI help.

What I did not delegate: the order of the work (decomposition committed first) and the final check of every section. Claude suggested K = 200 from the 4a table; I checked the table and agreed. I can explain each principle cited in §2 in my own words.

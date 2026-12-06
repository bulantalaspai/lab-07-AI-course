# DECOMPOSITION — the task in named parts, before any code

**The task.** Find an ordering policy for the shop by three routes (order-up-to sweep, value iteration,
Q-learning), score all three by one rule, repeat the comparison with one condition changed (a delivery
fee K > 0, then an equal budget of days), and recommend one route in writing.

This plan is written from the README alone, before the notebook is opened.

## 1. The subproblems

There are five subproblems. Subproblem 2 contains the three routes. They return the same kind of
output, but each one is listed separately because each needs different inputs.

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop** | The rules of one day: the stock on the shelf in the morning, the order, the demand, the sales and the day's profit in tenge, including the delivery fee K on any day with an order. Everything else uses it. It does not choose a policy and does not judge one. |
| S2a | **Order-up-to sweep** | Simulates the shop under the rule "order enough to bring the shelf up to S" for a range of S and keeps the best S it found. |
| S2b | **Value iteration** | Is given the whole model (transition probabilities `P`, rewards `R`). It repeats the Bellman optimality backup until `V` stops changing and returns the optimal policy exactly. |
| S2c | **Q-learning** | Does not know `P` or `R`. It learns `Q(s, a)` from days of experience, one sampled day per update, and returns the greedy policy. |
| S3 | **Scoring** | Applies one rule to every route. It takes a policy and returns its exact expected discounted return from a starting stock of 5 (γ = 0.95, endless shop). Regret = optimum − score. |
| S4 | **Comparison** | Runs the three routes under identical conditions: same shop, same γ, same scoring rule, same ten seeds. It does this first on the lecture shop (K = 0), then with a delivery fee K > 0, then with equal day budgets for the two routes that use days. It collects regret and cost and writes `results.json`. |
| S5 | **Conclusion** | Reads the comparison and says which route I recommend, for which shop manager, and under which conditions another route should be chosen. |

Every route returns the same thing: a policy "if X units are on the shelf, order Y".

**No overlap.** Each output comes from exactly one subproblem. S1 produces the outcome of a day, S2
produces policies, S3 produces scores and regret, S4 produces the tables and `results.json`, and S5
produces the recommendation. A route returns a policy but never the number it is judged by. Scoring
judges policies but never chooses one.

**Completeness.** Every part of the README is covered by at least one subproblem:

| README part | Covered by |
|---|---|
| Part 1: the shop, the scoring rule, scores of the order-up-to levels | S1, S3, S2a |
| Part 2a: the value-iteration backup | S2b |
| Part 2b: `epsilon_greedy` and `q_update` | S2c |
| Part 3: all three routes side by side | S4 (using S3) |
| Part 4a–4c: a range of fees, my chosen K, equal day budgets | S4 |
| Part 5: `results.json` | S4 |
| `JUSTIFICATION.md` | S5 |

To check that the set is complete, a reader can go down this table. To check that no part appears
twice, they can use the "comes from exactly one subproblem" list above.

**Could the set be smaller?** S3 could be folded into S4, since only the comparison calls it. I keep it
separate because it is the referee: one function, a policy in and a number out, called for every route,
seed and fee. If it lived inside the comparison, one route could easily end up scored differently from
another. The three routes could also be one subproblem, "find a policy", and S2 does group them that
way. Inside S2 I still split them, because each needs a different input (a simulator to sweep, the full
model, days of experience), and that difference is what the comparison is about.

## 2. Inputs, outputs and data flow

**Notation.** A state `s` is the stock in the morning, an integer `0 … n_states − 1`. An action `a` is
the number of units ordered, an integer `0 … n_actions − 1`. In some states not every order is legal (for
example, one the shelf cannot hold). `n_states` and `n_actions` come from the shop's parameters and are
not fixed here. A **policy** is an integer array of shape `(n_states,)`, where `policy[s]` is the order
in state `s`.

| Subproblem | Input | Output |
|---|---|---|
| S1 Shop | shop parameters (prices in tenge, demand, capacity, `order_fixed_cost` K ≥ 0: float); for one day: `s: int`, `a: int`, a random generator | one day: `reward: float` (tenge), `s_next: int`. The model: `P: float (n_states, n_actions, n_states)`, each `P[s, a, :]` sums to 1. The axis order is my assumption; the harness may store P with the action first, and the backup must follow whatever the harness uses. `R: float (n_states, n_actions)`, the expected profit of one day |
| S2a Sweep | the day function of S1, the levels to try `S: list[int]`, a day budget `int`, `seed: int` | best `S: int`, `policy: int (n_states,)`, days used `int` |
| S2b Value iteration | `P`, `R`, `γ: float`, tolerance `float`, maximum iterations `int` | `V: float (n_states,)`, `Q: float (n_states, n_actions)`, `policy: int (n_states,)`, iterations `int`, backups `int` |
| S2c Q-learning | the day function of S1 (never `P` or `R`), `γ`, days `int`, `seed`, ε = 0.2, α₀ = 0.5, `alpha_half_life` = 50 | `Q: float (n_states, n_actions)`, greedy `policy: int (n_states,)`, days used `int`, backups `int` |
| S3 Scoring | `policy: int (n_states,)`, `P` and `R` from S1, γ = 0.95, starting stock 5 | `score: float` (tenge); `regret = score(optimal policy) − score(policy)`, a float ≥ 0 |
| S4 Comparison | S1–S3, fees {0, K}, ten seeds `list[int]`, day budgets from 1,000 to 100,000 | for each route, fee and budget: regret mean, sd, min and max over the seeds; cost in env steps, backups and sec/run; `results.json` |
| S5 Conclusion | the tables and `results.json` from S4 | the recommendation in `JUSTIFICATION.md`: the route, the manager, the conditions that would reverse it, every number traced to the notebook |

**The parts I write**, in more detail:

- *Backup* (inside S2b): `V (n_states,) → Q (n_states, n_actions)`, with
  `Q[s, a] = R[s, a] + γ · Σ_s' P[s, a, s'] · V[s']`. The driver repeats it with `V[s] = max_a Q[s, a]`
  until `V` settles.
- *`epsilon_greedy`* (inside S2c): `(Q[s], legal actions, ε, rng) → a: int`. With probability ε it picks a
  random legal action; otherwise it picks the legal action with the highest `Q[s, a]`.
- *`q_update`* (inside S2c): `Q[s, a] ← Q[s, a] + α · (r + γ · max_a' Q[s_next, a'] − Q[s, a])`, with
  `α = α₀ / (1 + n / 50)`, where `n` is the number of times `(s, a)` has already been updated. The shop has
  no end state, so the update on the last day of a run still looks ahead: that day is a truncation, not a
  termination.

**Data flow**, in the order it runs:

1. S1 builds the shop for a given fee K: the day function and the model (`P`, `R`).
2. S2b takes `P`, `R` and returns the optimal policy. S3 scores it, and that score is the **optimum**,
   the reference for every regret.
3. S2a takes the day function and returns an order-up-to policy for each of the ten seeds.
4. S2c takes the day function and returns a Q-learning policy for each of the ten seeds.
5. S3 scores every policy from steps 3 and 4 and returns its score and regret.
6. S4 repeats steps 1–5 for K = 0 and for my K > 0, and steps 3–5 for each day budget. It aggregates
   over the ten seeds and writes `results.json`.
7. S5 reads the tables from S4 and writes the recommendation.

```
S1 Shop ──day function──► S2a sweep ─────────┐
   │     ──day function──► S2c Q-learning ────┤ policies
   ├──── P, R ──────────► S2b value iteration ┤
   └──── P, R ──────────► S3 scoring ◄────────┘
                              │ score, regret
                              ▼
                     S4 comparison ──► results.json ──► S5 conclusion
```

**Implementing one part alone.** Each row of the table gives the inputs and outputs with types. S2a and
S2c need only the signature of the day function, S2b needs only `P` and `R`, and S3 needs only a policy
and the model. None of them needs to know how the others work.

**When the input is wrong or the result is unusable.** The rule is to fail loudly and never pass a bad
result on silently.

- **S1:** an illegal order (negative, or not legal in state `s`) raises an error and is not clipped. A
  silent fix would hide a bug in the route that asked for it.
- **S2b:** before use, the backup must pass `check_bellman_backup`. If `V` has not settled by the maximum
  number of iterations (the largest change is still above the tolerance), the route reports "not
  converged" with that last change. Its policy is then not used as the optimum, and no regret is
  computed from it.
- **S2a:** if the budget is below what the sweep needs (the README gives at least 2,200 days), the route
  reports the days it actually used and does not pretend it kept to the budget.
- **S2c:** before use, `epsilon_greedy` and `q_update` must pass `check_q_learning`. A `NaN` or infinite
  value in `Q` stops the run. A state-and-order pair that was never visited keeps its initial value. If
  the greedy policy picks it, the result is legitimate but bad: it is scored as it is and not hidden.
- **S3:** a policy of the wrong shape, or with an illegal order in any state, is refused with an error and
  is not scored as 0. Under this rule no policy can score above the optimum (README). If one does,
  beyond rounding, there is a bug in S2b or S3, and the comparison stops.
- **S4:** a run that fails is reported as failed, and each number says how many seeds it comes from. A
  difference between two routes smaller than the spread across seeds is reported as "not yet a
  finding".
- **S5:** a number the notebook did not print is not used.

## 3. Constraints, assumptions and the reason for the split

**Constraints**

| Constraint | Bears on |
|---|---|
| Q-learning never sees `P` or `R`, only days from the day function | S2c |
| The sweep only simulates, and it considers only order-up-to rules | S2a |
| Value iteration uses `P` and `R`, and no days | S2b |
| One scoring rule: exact expected discounted return, γ = 0.95, starting stock 5, endless shop, no simulation noise | S3, and through it S4 |
| A route may use its own estimate to *choose* a policy, but the number reported for it always comes from S3: routes do not score themselves | S2, S3, S4 |
| Scoring may use `P` and `R`: it is the referee, not a route | S3 |
| Same shop, same γ and the same ten seeds for every route in a comparison; one condition changes at a time (first the fee K, then the day budget) | S4 |
| Cost is reported next to accuracy: env steps, backups, sec/run | S4 |
| Q-learning's defaults: α₀ = 0.5, decaying as α₀ / (1 + n / 50), ε = 0.2; any change is declared | S2c |
| Every number in the write-up is one the notebook printed, with its fee, seeds and days | S5 |

**Assumptions**

| Assumption | Matters for |
|---|---|
| The model (`P`, `R`) describes exactly the same shop as the day function | the fairness of S2b against S2c; S3 |
| Tomorrow depends only on today's stock and today's order (the Markov property), and demand does not change over time | S2b, S2c, S3 |
| Ten seeds are enough to see how far one run can be trusted | S4, S5 |
| γ = 0.95 and a starting stock of 5 reflect what the manager cares about | S3, S5 |
| Q-learning's default α and ε are reasonable (the README says they come from a small hand sweep, not further tuning) | S2c, S4 |
| The invented shop resembles a real one | S5 |

**Why this split.** The split follows the question the lab asks: which route should be trusted? A fair
answer needs the routes being compared (S2) kept apart from the shop they run on (S1) and from the
referee that judges them (S3). S4 then changes one condition at a time, and S5 is the only part that
interprets the numbers.

**A rejected alternative.** I considered letting each route evaluate its own policy: the sweep by its
simulated average profit, value iteration by its own `V(5)`, Q-learning by its own `max_a Q(5, a)`. The
comparison would then simply collect those numbers. I rejected this because the comparison would not be
fair, as if students graded their own exams. Each route would also use a different measure. Value
iteration's number is exact, the sweep's contains simulation noise, and Q-learning's takes the maximum of
noisy estimates, which tends to be too high. A difference between routes would then mix how good the
policy is with how good the route's self-assessment is. One referee, S3, removes that mix.

**The most dangerous assumption** is that the invented shop resembles a real one. If it does not, all
three routes, the scoring and the comparison still run correctly, and nothing in the notebook warns me.
But the recommendation in S5 would not carry over to a real shop. In particular, the advantage of value
iteration rests on knowing `P` and `R` exactly. A real manager has at best an estimate of them, and with
a wrong model value iteration returns a policy that is optimal for the wrong shop.

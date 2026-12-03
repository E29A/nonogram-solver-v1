# Nonogram solver

Entry for make.fun's [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty.

One Node 22 program (`main.ts`, no dependencies) answers all 10 instances in a set.
Method: exact DP line solving with propagation, reinforced belief propagation over
row/column chain factors, flip-branch repair search on near-solutions, confidence
decimation with backtracking, and a DFS finish. Deterministic work budgets
(BP iterations / search nodes), never wall clock, so two runs write identical bytes.

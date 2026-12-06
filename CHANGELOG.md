# Changelog

## 1.0.0 (2026-12-06)

First stable release. The experiments are complete and every number in the README,
[docs/FINDINGS.md](docs/FINDINGS.md) and [docs/RESULTS.md](docs/RESULTS.md) comes
from `results/ledger.jsonl`:

- CIFAR-10 with ResNet-20 on seeds 42 to 47, a controlled client-size experiment
  (other forgotten clients, and the forgotten client cut to fewer samples), and
  three federations trained for 70 rounds instead of 30.
- A second architecture (VGG-11, seeds 42 to 44) and a second dataset (PathMNIST,
  seeds 42 to 47).
- Five verifiers (V1 loss-threshold membership, V2 canary trigger, V3 client-level
  LiRA, V4 distance to the retrain oracle, V5 confidence permutation test) against
  the retrain oracles, four unlearning methods, a server that does nothing and a
  dishonest server that only erases the canary.
- Project page: https://aaditripi18.github.io/Proof-of-Forgetting/

Also in this release: CI actions on Node 24 (checkout and setup-python v7).

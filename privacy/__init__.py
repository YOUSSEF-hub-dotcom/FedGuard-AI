"""Phase 5 - privacy & security engineering.

* ``encryption``          - TLS certificates + Flower credentials
* ``secure_aggregation``  - Flower SecAgg+ (real protocol, in-process driver, audit record)
* ``differential_privacy``- Opacus DP-SGD + (epsilon, delta) accounting
* ``audit`` / ``run_privacy_checks`` - automated verification -> evaluation/privacy_metrics.json + report

Submodules are imported lazily by their users so `import privacy` stays dependency-free.
"""

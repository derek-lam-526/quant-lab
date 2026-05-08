# QuantLab Extension Templates

These files are copy-and-edit starting points for the parts of QuantLab that users are expected to customize.

They are intentionally kept outside `src/quantlab/` so they do not become live code until you copy them into the right package and register them. Each template includes the usual registration notes in comments.

## Python Templates

| Template | Copy to | Register in |
|---|---|---|
| `python/portfolio_model_template.py` | `src/quantlab/portfolio_lab/models/<name>.py` | `src/quantlab/portfolio_lab/models/__init__.py` and `src/quantlab/cli/portfolio_commands.py` |
| `python/trading_strategy_template.py` | `src/quantlab/trading_lab/strategies/<name>.py` | `src/quantlab/trading_lab/strategies/__init__.py` and `src/quantlab/cli/trading_commands.py` |
| `python/factor_template.py` | Usually split between `src/quantlab/factor_lab/registry.py` and `src/quantlab/factor_lab/library.py` | `FACTOR_REGISTRY` and `compute_raw_factor()` |
| `python/indicator_template.py` | One of `src/quantlab/indicators/*.py` | `src/quantlab/indicators/__init__.py` |
| `python/risk_method_template.py` | `src/quantlab/risk_lab/monte_carlo.py` or a new helper module | `src/quantlab/risk_lab/registry.py` and `src/quantlab/risk_lab/engine.py` |
| `python/stress_scenario_template.py` | `src/quantlab/risk_lab/scenarios.py` | `HISTORICAL_SCENARIOS` |
| `python/data_source_template.py` | `src/quantlab/qdata/sources/<name>.py` | `DataSource` enum and `src/quantlab/cli/data_commands.py` |

## Config Templates

| Template | Copy to | Use with |
|---|---|---|
| `configs/universe_template.yaml` | `configs/universes/<name>.yaml` | `quantlab data ingest --universe <name>` |
| `configs/alpha_experiment_template.yaml` | `configs/alpha/<name>.yaml` | `quantlab alpha validate/run --config ...` |
| `configs/factor_run_template.yaml` | `configs/factor/<name>.yaml` | `quantlab factor run --config ...` |

## Suggested Workflow

1. Copy the closest template.
2. Rename classes, functions, and config names.
3. Register the new object in the files listed above.
4. Add a narrow test in `tests/`.
5. Run the related CLI command with a small universe first.

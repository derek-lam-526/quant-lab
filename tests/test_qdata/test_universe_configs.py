from pathlib import Path

from quantlab.qdata.universe import list_universes, load_universe


def test_all_universe_configs_are_listed():
    config_dir = Path("configs/universes")
    expected = sorted(path.stem for path in config_dir.glob("*.yaml"))

    assert list_universes() == expected


def test_all_universe_configs_load():
    config_dir = Path("configs/universes")

    for path in sorted(config_dir.glob("*.yaml")):
        universe = load_universe(path.stem)
        assert universe.name == path.stem
        assert universe.symbols

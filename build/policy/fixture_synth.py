"""fixture_synth — minimal living example (used by scripts/fixture_test.py): category filter,
unscored -> row-order prefix source."""

PROJECT_COLUMNS = ["category", "uuid"]
CFG = {"policy_id": "fixture_synth", "selected": {"rqa", "textbooks"}}


def apply(row, cfg):
    return (row.get("category") in cfg["selected"]), 0, 10

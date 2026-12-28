"""synth_reasoning — Nemotron-Pretraining-Specialized-v1 subset selection via metadata.category;
CC-BY-4.0 subsets only (RQA / Math-Textbooks / InfiniByte-Reasoning); no instruction/thinking rows."""

PROJECT_COLUMNS = ["metadata"]                              # top-level name in chunks
CFG = {
    "policy_id": "synth_reasoning",
    "categories_selected": {
        "Nemotron-Pretraining-RQA",
        "Nemotron-Pretraining-Math-Textbooks",
        "Nemotron-Pretraining-InfiniByte-Reasoning",
    },
    "categories_rejected": {
        "Nemotron-Pretraining-Scientific-Coding",   # GFDL-1.3
        "Nemotron-Pretraining-Wiki-Rewrite",        # CC-BY-SA-4.0
        "Nemotron-Pretraining-STEM-SFT",            # instruction rows
    },
}


def apply(row, cfg):
    cat = (row.get("metadata") or {}).get("category") if isinstance(row.get("metadata"), dict) else row.get("category")
    if cat in cfg["categories_selected"]:
        return True, 0, 10            # unscored -> row-order prefix source
    return False, 0, 10

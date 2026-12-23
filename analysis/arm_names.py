"""The explorer arms' names now, for runs stored under the old ones (AGENTS.md's table)."""

import re

RENAMED = {"disagree_ensemble_p2e_lr": "disagree", "disagree_ensemble": "disagree_wm_lr",
           "novelty_urlb": "novelty"}  # old: now, by the first a name starts with


def arm_name(policy):
    """A run's arm by its name now, from its config's policy; a variant keeps its suffix. The name
    novelty has meant two arms: with the class NoveltyPolicy it is the old one, now novelty_kth."""
    name = policy["name"]
    for old, new in RENAMED.items():
        if name.startswith(old):
            return new + name[len(old):]
    if re.match(r"novelty($|_h\d)", name) and policy["_target_"].endswith(".NoveltyPolicy"):
        return name.replace("novelty", "novelty_kth", 1)  # _h<horizon>: explorer_cem_horizon_grid's
    return name

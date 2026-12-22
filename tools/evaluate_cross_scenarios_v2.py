"""Current v2 evaluator entry point (historical v1 stays reproducible).

The v1 functions accept rules_version="v1" by default so archived saved
summaries still recompute identically. New evaluations should import this
module, which selects the corrected rules. It never calls a model.
"""
from evaluate_cross_scenarios import evaluate as _evaluate_v1
from evaluate_cross_scenarios import evaluate_turn as _evaluate_turn_v1


def evaluate(rows, threads):
    return _evaluate_v1(rows, threads, rules_version="v2")


def evaluate_turn(spec_turn, row, thread_id, group, scenario, turn_index):
    return _evaluate_turn_v1(spec_turn, row, thread_id, group, scenario, turn_index, rules_version="v2")

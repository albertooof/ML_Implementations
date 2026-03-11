def decide_outcome(rules, outcomes, data_point):
    """
    Traverses a rule-based decision tree to determine the outcome for a given data point.

    This function walks through a chain of rules, evaluating each one against the
    provided data point, and follows the corresponding branch until it reaches a
    terminal outcome (a value not present as a key in `outcomes`).

    Args:
        rules (dict): A dictionary mapping rule names to their configuration.
                      Each rule must have:
                        - "type"  (str): Either "bigger" (>) or any other value,
                                         which defaults to a "smaller" (<) check.
                        - "value" (any): The threshold value to compare against.
                      Example:
                        {
                            "rule1": {"type": "bigger", "value": 50},
                            "rule2": {"type": "smaller", "value": 20}
                        }

        outcomes (dict): A dictionary mapping rule names to their branching results.
                         Each entry maps a rule name to a dict with True/False keys,
                         indicating which rule (or final output) to jump to next.
                         A value of None signals an early exit with no output.
                         Example:
                           {
                               "rule1": {True: "rule2", False: "reject"},
                               "rule2": {True: None,    False: "approve"}
                           }

        data_point (dict): A dictionary of feature values for a single observation,
                           keyed by rule name.
                           Example: {"rule1": 60, "rule2": 15}

    Returns:
        str or None: The final outcome label (a key not found in `outcomes`),
                     or None if a None-branch is encountered before reaching
                     a terminal node.

    Behavior / Traversal logic:
        1. Always starts at "rule1".
        2. At each step, fetches the rule's type and threshold, then reads the
           corresponding feature value from `data_point`.
        3. Evaluates the condition:
             - "bigger" → data_value > rule_value  →  result = True or False
             - anything else → data_value < rule_value  →  result = True or False
        4. Uses `result` to look up the next node in `outcomes[current_rule]`.
        5. If the next node is None → returns None immediately (early exit).
        6. If the next node is not a key in `outcomes` → it's a leaf/terminal
           node, so the while-loop exits and returns it as the final outcome.

    Limitations / Gotchas:
        - The entry point is hardcoded to "rule1"; the tree always starts there.
        - Only two comparison types are supported: strict greater-than and
          strict less-than. There is no "equal", ">=", or "<=" handling.
        - If `current_rule` is a key in `outcomes` but NOT in `rules`, a
          KeyError will be raised — the two dicts must stay in sync.
        - `output` is updated to `current_rule` on each iteration, but it is
          only ever returned in the None-branch early-exit case; in the normal
          exit path the last value of `current_rule` (the terminal node) is
          returned directly. The `output` variable is therefore redundant for
          the normal path.
    """

    current_rule = "rule1"   # Entry point — traversal always begins here
    output = None            # Tracks the last valid node visited (used on early exit)

    # Continue traversing as long as the current node is an internal rule node
    while current_rule in outcomes:
        rule_type  = rules[current_rule]["type"]    # "bigger" or fallback "smaller"
        rule_value = rules[current_rule]["value"]   # Threshold to compare against
        data_value = data_point[current_rule]       # The actual feature value for this rule

        # Evaluate the rule condition to get a boolean branching key
        if rule_type == "bigger":
            result = data_value > rule_value   # True if data exceeds the threshold
        else:
            result = data_value < rule_value   # True if data is below the threshold

        # Follow the branch corresponding to the result (True or False)
        current_rule = outcomes[current_rule][result]

        # A None branch means "no decision can be made" — exit early
        if current_rule is None:
            return output   # Returns None (or the last valid node if output was updated)

        output = current_rule   # Save the current node in case the next branch is None

    # current_rule is now a terminal/leaf node (not in outcomes) — this is the final answer
    return current_rule
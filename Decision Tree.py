def decide_outcome(rules, outcomes, data_point):
    current_rule = "rule1"
    output = None
    while current_rule in outcomes:
        rule_type = rules[current_rule]["type"]
        rule_value = rules[current_rule]["value"]
        data_value = data_point[current_rule]

        if rule_type == "bigger":
            result = data_value > rule_value
        else:
            result = data_value < rule_value

        current_rule = outcomes[current_rule][result]
        if current_rule is None:
            return output
        output = current_rule
    return current_rule
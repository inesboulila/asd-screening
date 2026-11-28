SEED = 42

TARGET = "Class/ASD"
ITEMS = [f"A{i}_Score" for i in range(1, 11)]
NUMERIC = ["age"]
CATEGORICAL = ["gender", "jaundice", "austim"]
FEATURES = ITEMS + NUMERIC + CATEGORICAL

# Used for subgroup auditing only; never model inputs.
AUDIT_COLS = ["gender", "ethnicity", "contry_of_res"]

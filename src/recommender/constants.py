"""
Project-wide constants.

Centralizing constants avoids magic strings and numbers scattered across
modules, which is a common source of bugs in large codebases.
"""

# Valid interaction event types. Using a frozenset makes membership
# checks O(1) and prevents accidental mutation.
VALID_EVENT_TYPES = frozenset({"view", "wishlist", "add_to_cart", "purchase"})

# Weights assigned to each event type when computing implicit feedback.
# Purchases carry more signal than views. These weights are used by
# popularity and collaborative models.
EVENT_WEIGHTS = {
    "view": 1.0,       # Weakest signal: user only looked at the item.
    "wishlist": 2.0,   # Moderate intent: user saved the item.
    "add_to_cart": 3.0,  # Strong intent: user is close to buying.
    "purchase": 5.0,   # Strongest signal: user actually bought.
}

# Default number of recommendations returned when the client does not
# specify a value.
DEFAULT_TOP_K = 10

# Hard upper bound on top_k to protect the service from expensive
# requests that could exhaust memory or CPU.
MAX_TOP_K = 100

# Column names expected in the raw interactions data. Defining them
# once makes renaming trivial and keeps validation consistent.
INTERACTION_COLUMNS = ("user_id", "product_id", "event_type", "event_time")

# Column names expected in the product catalog.
CATALOG_COLUMNS = ("product_id", "title", "category", "price")

# Minimum number of interactions a user must have to be retained during
# preprocessing. Users below this threshold are too sparse to model.
MIN_USER_INTERACTIONS = 3

# Minimum number of interactions an item must have to be retained.
MIN_ITEM_INTERACTIONS = 5

# Threshold for Population Stability Index (PSI) above which we consider
# a feature to have drifted significantly and flag for retraining.
PSI_RETRAIN_THRESHOLD = 0.3

# Threshold for PSI above which we emit a warning alert.
PSI_WARNING_THRESHOLD = 0.2
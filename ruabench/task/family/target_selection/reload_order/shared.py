"""Order revelation predicate shared by W-U14 and native scoring."""


def order_revealed(state):
    order = state["order"]
    return state["entities"][order["cover_id"]]["displacement_m"] > order["reveal_threshold_m"]

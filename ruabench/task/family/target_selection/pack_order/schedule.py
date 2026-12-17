"""Seeded order proposals; future values stay private to the task evaluator."""

from dataclasses import dataclass
from itertools import combinations

GOODS = ("cargo3", "cargo2", "cargo0")
LABELS = dict(zip(GOODS, "ABC"))
ORDERS = tuple(combinations(GOODS, 2))


@dataclass(frozen=True)
class OrderSchedule:
    initial: tuple[str, str]
    revision: tuple[str, str] | None
    change_at_s: float | None


def sample_schedule(rng, probability, window):
    initial = rng.choice(ORDERS)
    if rng.random() >= probability:
        return OrderSchedule(initial, None, None)
    return OrderSchedule(
        initial, rng.choice(tuple(p for p in ORDERS if p != initial)), rng.uniform(*window)
    )


def order_page(order):
    return "order_" + "".join(LABELS[n].lower() for n in GOODS if n in order)

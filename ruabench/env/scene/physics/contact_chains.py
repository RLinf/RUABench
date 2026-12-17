"""Same-physics-step contact paths through movable objects only."""

from collections import deque


def below(path, root):
    return isinstance(path, str) and (path == root or path.startswith(root + "/"))


def robot_contact_chains(
    pairs, entity_paths, robot_paths, movable_paths, *, sources=None, include_direct=False
):
    """Return target -> intervening entity IDs, never joining different steps.

    Fixed surfaces and mechanisms cannot relay contact. Resolve complete prim
    ancestry, preferring a nested entity over its containing root. Unknown and
    foreign-environment colliders do not participate in the graph.
    """
    if not movable_paths or not pairs:
        return {}
    if not sources:
        if not robot_paths or not any(
            below(p, r)
            for pair in pairs
            if isinstance(pair, (list, tuple)) and len(pair) == 2
            for p in pair
            for r in robot_paths
        ):
            return {}
    roots = sorted({**entity_paths, **movable_paths}.items(), key=lambda p: -len(p[1]))
    robot = object()
    resolved = {}

    def owner(path):
        if not isinstance(path, str):
            return None
        if path not in resolved:
            resolved[path] = (
                robot
                if any(below(path, root) for root in robot_paths)
                else next((name for name, root in roots if below(path, root)), None)
            )
        return resolved[path]

    graph = {}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        a, b = (owner(path) for path in pair)
        if a is None or b is None or a == b:
            continue
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    visited = {robot}
    queue = deque([(robot, ())])
    for name, path in (sources or {}).items():
        if name in movable_paths:
            visited.add(name)
            queue.append((name, tuple(path)))
    chains = {}
    while queue:
        current, path = queue.popleft()
        for other in sorted(graph.get(current, set()) - visited, key=str):
            visited.add(other)
            if other in entity_paths and (path or include_direct):
                chains[other] = path
            if other in movable_paths:
                queue.append((other, (*path, other)))
    return chains

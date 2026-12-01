"""Offline preparation helpers; task execution does not import this package."""


def read_task_profile(path, variant=None):
    """Read raw task settings without resolving owner-relative asset paths."""
    from copy import deepcopy
    from pathlib import Path

    import yaml

    from rbench.utils.config import merge

    document = deepcopy(yaml.safe_load(Path(path).read_text()))
    choices = document.pop("variants", {})
    if variant is None:
        return document
    profile = deepcopy(choices[variant])
    inherit = profile.pop("inherit", True)
    return merge(document, profile, atomic_keys={"asset"}) if inherit else profile


def write_task_profile(path, profile, variant=None):
    """Keep prepared choices in the task's single YAML file."""
    from copy import deepcopy
    from pathlib import Path

    import yaml

    path = Path(path)
    document = yaml.safe_load(path.read_text()) if path.exists() else {}
    profile = deepcopy(profile)
    profile.pop("variants", None)
    if variant is None:
        choices = document.get("variants", {})
        document = profile
        if choices:
            document["variants"] = choices
    else:
        document.setdefault("variants", {})[variant] = {"inherit": False, **profile}
    path.write_text(yaml.safe_dump(document, sort_keys=False))

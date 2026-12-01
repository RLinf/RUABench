"""User prompt body for a single RBench evaluation episode."""


def user_prompt(variables=None):
    return (
        "Call observe and read the complete task instruction and timing mode. "
        "Identify the next target and destination from the images, localize as needed, "
        "then execute with the shared approach, manipulation and recovery guidance. "
        "Inspect returned evidence after each action and report the native outcome."
    )

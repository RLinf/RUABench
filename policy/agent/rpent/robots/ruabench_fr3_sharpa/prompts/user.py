"""User prompt body for a single FR3 + Sharpa RUABench evaluation episode."""


def user_prompt(variables=None):
    if (variables or {}).get("policy_mode") == "code":
        return (
            "Run this first cell with the python tool and inspect the returned images.\n\n"
            "```python\n"
            "obs = robo.observe()\n"
            "if obs.get('error'):\n"
            "    print(obs['error'])\n"
            "else:\n"
            "    print(obs['instruction'], obs['environment_status'])\n"
            "    if obs.get('task_description') and obs['task_description'] != obs['instruction']:\n"
            "        print(obs['task_description'])\n"
            "    meta = obs.get('control_metadata', {})\n"
            "    print(obs['step'], obs['image_order'], obs['depth_available'],\n"
            "          'profile=', meta.get('robot_profile'), 'tactile=', meta.get('tactile_feedback', False))\n"
            "```\n\n"
            "Follow the complete instruction, including its order and final conditions. "
            "Use current evidence to choose each action and the native environment status "
            "to report the outcome."
        )
    return (
        "Call observe and read the complete task instruction and timing mode. "
        "Identify the next target and destination from the images, localize as needed, "
        "then execute with the shared approach, manipulation and recovery guidance. "
        "Inspect returned evidence after each action and report the native outcome."
    )

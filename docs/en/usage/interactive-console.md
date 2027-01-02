> [Docs Home](../README.md) · [Usage](README.md) · [Online Version ↗](https://ruabench.github.io/docs/interactive-console.html) · [Chinese](../../zh/usage/interactive-console.md)

# Simulation Console

The simulation console supports Skydive. Run the simulation on a Linux host, then open the console in a browser on that host or on another Linux, macOS, or Windows computer.

<a id="install"></a>
## Install the environment

On the Linux host, use a revision of [RUABench](https://github.com/RLinf/RUABench/tree/1dec5a91e447f012cf9772216675380ac7c92042) that includes `scripts/skydive/` and run the commands below from the repository root. Skip the first and last lines if you have already [installed Isaac Sim](installation.md#installation-simulator) and [downloaded the scene assets](installation.md#installation-download-the-assets).

```bash
bash scripts/install.sh isaac
bash scripts/install.sh planner
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv pip install --python .venv-isaac/bin/python Pillow av==16.1.0
bash scripts/download_assets.sh --dir ./assets
```

The machine opening the browser needs Python 3.9 or later. For remote access, it also needs an OpenSSH client and a matching RUABench checkout.

<a id="connect"></a>
## Configuration

<a id="connect-host"></a>
### Simulation host

Create `~/.config/ruabench/skydive.env` once from the repository root:

```bash
mkdir -p "$HOME/.config/ruabench"
cp -n scripts/skydive/remote-env.example.sh "$HOME/.config/ruabench/skydive.env"
chmod 600 "$HOME/.config/ruabench/skydive.env"
```

The template assumes the repository lives at `~/RUABench` with assets in `~/RUABench/assets`. If your checkout is elsewhere, set `RUABENCH_PROJECT_ROOT` to its absolute path. If assets are stored separately, point `RUABENCH_USD_ASSETS` to the directory containing `scenes/` and `robots/`.

<a id="connect-client"></a>
### Remote client

Skip this if you open the browser directly on the Linux host. Otherwise, confirm that SSH login to the host works, copy `settings.example.json` to `settings.json` inside `scripts/skydive/`, set `host` to your SSH alias, hostname, or IPv4 address, and keep `idle` as `true` to pick a task before starting an episode:

```json
{
  "host": "simulation-host",
  "idle": true
}
```

<a id="start"></a>
## Launch the console

Go to `scripts/skydive/` on the machine running your browser. On the Linux host itself, pass `--local` to run locally and ignore any `host` saved in `settings.json`:

```bash
./start.sh --local --idle
```

From a remote machine, run the launcher for your OS. Each reads `settings.json` from the same directory.

| Operating system | How to launch |
| --- | --- |
| **Linux** | Run `./start.sh` in a terminal. |
| **macOS** | Double-click `Start-Mac.command`, or run `./Start-Mac.command` in Terminal. |
| **Windows** | Double-click `Start-Windows.cmd`, or run `.\Start-Windows.cmd` in PowerShell. |

Your browser opens `http://127.0.0.1:8765/` automatically. Keep the terminal running.

<a id="prompts"></a>
## Skydive prompts

No prompt is needed to launch the console. Choose one of the two workflows below.

<a id="automatic"></a>
### Automate the test

Before the episode starts, send Codex the prompt below along with the task ID, layout seed and timing mode. The prompt asks Codex to start the episode, hand control to Skydive and collect the results.

```text
Run one RUABench trial with Skydive. Handle setup, handoff, monitoring and results. Leave all robot actions to Skydive. Do not give it a solution or take over the controls.

1. On the workstation, open scripts/skydive in the repository. Check my full task ID, seed, timing mode, tactile setting and recording request. Run python3 start.py --show-config to confirm the host, remote profile and local port. Report any missing settings or permissions. Keep SSH host verification enabled. Never include passwords or private keys in prompts.
2. Check the local URL for an existing console. If an episode exists, verify its task, seed, mode and ID. Take over only an episode I explicitly selected and have not already assigned to Skydive. Resolve any mismatch, loading state or uncertainty before proceeding. Do not restart or reset.
3. For a new episode, run python3 start.py --list-tasks and then python3 start.py --check --task TASK_ID --seed SEED --mode MODE with the requested values in place of the uppercase placeholders. Use --tactile or --no-tactile on the check and launch commands to match the requested sensing option. Stop and report a failed check or no idle GPU. If the local service is absent, run python3 start.py --idle --open in a separate terminal and keep it running. Reuse an idle service. Reuse any --config file and --remote-profile name with every start.py command. In the standalone package, run these commands next to start.py.
4. Create a fresh Skydive session. Select the local console window and verify that Skydive can see it and use the mouse and keyboard. Start any requested screen recording. If the page is in Chinese, click EN before handing over control. In Session (the timing mode button), choose the task, mode, seed and sensing option. Click Start episode once. Skip this step for an existing episode. Online timing starts as soon as the episode loads.
5. Once both views and the state are ready, run python3 -m app.prompt --lang en in the same directory. Pass --port with the actual port if overridden. Match the output to the task and episode. Send the full output verbatim to Skydive once. Keep these setup instructions separate. Keep the console visible and avoid stealing focus.
6. Monitor frame timestamps, simulation time and receipts. If Skydive reports a slow connection, check its activity and the console separately. Never resend an uncertain command, end the episode on its behalf, change seeds or retry the trial. Record and report problems.
7. After the native report arrives, download JSON from History. Match run.episode to run.report.episode_id. Report the task, seed, mode, episode ID, action count (length of actions), keyboard action count (source is keyboard), valid, success, score, at_score and any anomalies. Use only run.report for scores and leave missing values blank. Stop any requested screen recording, verify the file and report its path. Keep the records and local service available, then stop.
```

<a id="manual"></a>
### Start the episode yourself

Click the timing mode in the top bar, choose a task and click **Start episode**. Once both the global and wrist views are ready, select the console window in Skydive and send it the prompt below.

```text
Use the open RUABench console to complete the current episode. Follow the task instruction at the top of the page. If the text is truncated, open Task details, read the full goal and close the dialog. Stop if the task or episode differs from the one requested.

Use the global and wrist views and the measured pose. In timed modes, act immediately without narrating a plan. Offline mode pauses between commands.
Click the task title to focus the page. Press K if keyboard control is off. If you need the active arm's shortcuts, press / and close the help dialog after reading. Tap one key at a time and wait for each receipt. Press comma to read the measured state. Check keyboard control after switching windows.
Click a camera view to read a point in the active arm's base frame. Check the step size and units before moving. Use Quick move when available. For two arms, select one in the header. After switching, check the wrist view, pick a fresh point and re-enable the keyboard. Keyboard input controls the active arm. To move both arms together, pick one action per side under Both arms, click Run together once and check both results. Use each arm’s own base frame and avoid crossing paths.
If the view goes stale or the outcome is unknown, stop and check History and the current state. Never repeat an unconfirmed action. Report any unresolved issue.
Use only visible console controls. Do not reset, start another episode, access the backend or run scripts. Once the goal is met, click Finish and confirm if the episode is still running. Stop when it ends or the episode ID changes. Briefly report the last receipt and the displayed result.
```

---

← Previous: [Policy Integration](policy-integration.md) &nbsp;|&nbsp; Next: [Configurations](configuration.md) →

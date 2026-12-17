"""Capture video frames via an explicit environment collaborator."""

from __future__ import annotations


class EpisodeRecordingController:
    """Coordinate video frame capture for an environment."""

    def __init__(self, env):
        self.env = env

    def start_render_recording(self):
        env = self.env
        env._mark_visuals_synced()
        for slot in env.slots:
            slot.world.scene.set_defer_visual_usd(env.renderer is not None)
        env.sync_render_frame()
        env.start_recording()

    def start_recording(self):
        """Reuse the ordinary video writer; finish encoder startup before episode time starts."""
        from ruabench.runner.recording.writers import BatchFrameRecorder

        env = self.env
        camera = env.config.environment.camera
        env.video_stream_indices = {}
        streams = []
        for view in env.renderer.view_names:
            for slot in env.slots:
                env.video_stream_indices[slot.index, view] = len(streams)
                streams.append(
                    {
                        "directory": str(slot.output / "video"),
                        "camera_name": view,
                    }
                )
        frame_bytes = max(1, len(streams) * camera.width * camera.height * 4)
        recording_capacity = min(
            64,
            max(BatchFrameRecorder.BUFFER_CAPACITY, (256 * 1024 * 1024) // frame_bytes),
        )
        env.video_writer = env.session.own(
            BatchFrameRecorder(
                env.output / "recording",
                streams,
                fps=camera.frequency_hz,
                size=(camera.width, camera.height),
                capacity=recording_capacity,
            )
        )
        if env.resource_meter is not None:
            env.resource_meter.pids.add(env.video_writer.process.pid)
        for slot in env.slots:
            for view in env.renderer.view_names:
                slot.recorders[view] = env.video_writer.statistics[
                    env.video_stream_indices[slot.index, view]
                ]
        if not env.video_writer.submit(
            env.renderer.rgba_frames,
            0.0,
            metadata={index: {} for index in range(len(streams))},
        ):
            raise RuntimeError("initial video frame was rejected")
        env.video_writer.wait_initial(env.stop.wait)
        env.renderer.bind_frame_recorder(env.video_writer)
        env.recorded_frame_id = env.renderer.last["frame_id"]

    def record_frame(self, frame, *, terminal_only=False):
        env = self.env
        if not any(slot.recorders for slot in env.slots):
            return
        if env.epoch is None or env.recorded_frame_id == frame["frame_id"]:
            return
        metadata = {}
        frame_time = frame["sim_time_s"]
        for slot in env.slots:
            terminal_time = (
                slot.start_step / env.config.environment.simulation.physics_hz
                + slot.terminal_state.get("sim_time_s", 0)
            )
            if terminal_only:
                if slot.active or not slot.valid or abs(frame_time - terminal_time) > 1e-9:
                    continue
            elif not slot.active and frame_time > terminal_time:
                continue
            for view in slot.recorders:
                index = env.video_stream_indices[slot.index, view]
                metadata[index] = {
                    "frame_id": frame["frame_id"],
                    "env_id": slot.index,
                    "episode_id": slot.episode_id,
                    "pose": frame["cameras"][view]["poses"][slot.index],
                }
        if metadata and not env.video_writer.submit(
            env.renderer.rgba_frames, frame_time, metadata=metadata
        ):
            raise RuntimeError(env.video_writer.error or "video recording queue full")
        env.recorded_frame_id = frame["frame_id"]

"""Memory sampling for a headless Kit renderer with one active RTX device."""

import logging
import threading
import time

_LOG = logging.getLogger(__name__)


class RendererMemoryMonitor:
    def __init__(self):
        import carb.settings
        import omni.resourcemonitor as rm

        self.settings = carb.settings.get_settings()
        self.interval_key = rm.timeBetweenQueriesSettingName
        self.interval = self.settings.get_as_float(self.interval_key)
        self.native = rm.acquire_resource_monitor_interface()
        self.events = self.native.get_event_stream()
        self.event_types = rm.ResourceMonitorEventType
        self.stop = threading.Event()
        self.lock = threading.Lock()
        # Warm up the public Kit interface before the first scored frame.
        self.pending = self._sample()
        self.peak_query_s = 0.0
        self.samples = 1
        self.errors = 0
        self.thread = threading.Thread(target=self._run, name="renderer-memory", daemon=True)
        self.thread.start()
        try:
            self.settings.set_float(self.interval_key, float("inf"))
        except BaseException:
            self.stop.set()
            self.thread.join()
            raise

    def _sample(self):
        # Kit exposes one active RTX device in this dedicated renderer.
        return (
            (self.native.get_total_device_memory(0), self.native.get_available_device_memory(0)),
            (self.native.get_total_host_memory(), self.native.get_available_host_memory()),
        )

    def _run(self):
        while not self.stop.wait(1):
            try:
                started = time.monotonic()
                sample = self._sample()
                self.peak_query_s = max(self.peak_query_s, time.monotonic() - started)
            except RuntimeError as exc:
                self.errors += 1
                if self.errors == 1:
                    _LOG.warning(
                        "Renderer memory sampling failed. Retrying in the background: %s", exc
                    )
                continue
            with self.lock:
                self.samples += 1
                self.pending = sample

    def publish(self):
        # Notify Kit subscribers on their usual thread using the latest completed sample.
        # The sampler never holds this lock across an OS or driver query.
        with self.lock:
            sample, self.pending = self.pending, None
        if sample is None:
            return
        for resource, (total, free) in zip(("device", "host"), sample, strict=True):
            prefix = "/persistent/resourcemonitor/"
            payload = {"totalMemory": total, "availableMemory": free}
            if resource == "device":
                # Kit numbers the single active render device from zero, even on NVML GPU N.
                payload["deviceIndex"] = 0
            kind = resource.upper() + "_MEMORY"
            self.events.push(int(getattr(self.event_types, kind)), payload=payload)
            warn = self.settings.get_as_bool(prefix + "send" + resource.title() + "MemoryWarning")
            fraction = self.settings.get_as_float(prefix + resource + "MemoryWarnFraction")
            mib = self.settings.get_as_int(prefix + resource + "MemoryWarnMB")
            if warn and free < max(total * fraction, mib * 1024**2):
                self.events.push(int(getattr(self.event_types, "LOW_" + kind)), payload=payload)
        self.events.pump()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.settings.set_float(self.interval_key, self.interval)
        print(
            f"Renderer memory monitor: {self.samples} samples, {self.errors} errors, "
            f"longest background query {self.peak_query_s:.3f}s",
            flush=True,
        )

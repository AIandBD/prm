"""Sample allocated-device memory including separate vLLM worker processes."""
from __future__ import annotations
import os
import threading


class DeviceMemoryMonitor:
    def __init__(self, interval=.1):
        import pynvml
        self.nvml=pynvml
        pynvml.nvmlInit()
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0].strip()
        self.handle=pynvml.nvmlDeviceGetHandleByIndex(int(visible)) if visible.isdigit() else pynvml.nvmlDeviceGetHandleByUUID(visible.encode())
        self.interval=interval
        self.peak=0
        self.samples=0
        self.initial=None
        self.stop=threading.Event()

    def sample(self):
        used=int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
        if self.initial is None:self.initial=used
        self.peak=max(self.peak,used);self.samples+=1

    def poll(self):
        while not self.stop.wait(self.interval):self.sample()

    def __enter__(self):
        self.sample()
        self.thread=threading.Thread(target=self.poll,daemon=True);self.thread.start()
        return self

    def __exit__(self,*exc):
        self.stop.set();self.thread.join();self.sample()

    def record(self):
        return {'sampled_peak_device_used_bytes':self.peak,'device_used_bytes_at_start':self.initial,
                'memory_sampling_interval_seconds':self.interval,'memory_samples':self.samples,
                'device_memory_scope':'NVML total allocated device memory, including vLLM workers and reserved cache; one task per device'}

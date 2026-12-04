import logging
import threading

from vigil.runtime.manager import CameraManager


class Dispatcher:
    def start(self):
        pass

    def stop(self):
        pass


class Matcher:
    def reload(self):
        pass


class Source:
    def __init__(self, checkpoint_id):
        self.checkpoint_id = checkpoint_id
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        pass


class Pipeline:
    def __init__(self, checkpoint_id):
        self.checkpoint_id = checkpoint_id
        self.ticked = threading.Event()
        self.tick_count = 0

    def tick(self):
        self.tick_count += 1
        self.ticked.set()

    def stats(self):
        return "chunks=0 vad=0 below=0 matched=0"


def _manager_with_workers(workers):
    return CameraManager(
        [],
        Dispatcher(),
        Matcher(),
        display=False,
        reload_interval_s=0,
        voice_workers=workers,
    )


def _run_in_thread(manager, monkeypatch):
    main_loop_entered = threading.Event()

    def wait_for_stop():
        main_loop_entered.set()
        manager._stop.wait()

    monkeypatch.setattr(manager, "_main_loop", wait_for_stop)
    thread = threading.Thread(target=manager.run)
    thread.start()
    assert main_loop_entered.wait(timeout=2)
    return thread


def test_run_starts_voice_worker_thread_per_checkpoint(monkeypatch):
    workers = [
        (Source("cp1"), Pipeline("cp1")),
        (Source("cp2"), Pipeline("cp2")),
    ]
    manager = _manager_with_workers(workers)
    run_thread = _run_in_thread(manager, monkeypatch)

    try:
        assert all(source.started for source, _ in workers)
        assert all(pipeline.ticked.wait(timeout=2) for _, pipeline in workers)
        assert all(pipeline.tick_count >= 1 for _, pipeline in workers)
    finally:
        manager.stop()
        run_thread.join(timeout=2)

    assert not run_thread.is_alive()


def test_voice_worker_thread_joins_on_stop(monkeypatch):
    worker = (Source("cp1"), Pipeline("cp1"))
    manager = _manager_with_workers([worker])
    run_thread = _run_in_thread(manager, monkeypatch)

    assert worker[1].ticked.wait(timeout=2)
    manager.stop()
    run_thread.join(timeout=2)

    assert not run_thread.is_alive()
    assert manager._threads
    assert all(not thread.is_alive() for thread in manager._threads)


def test_voice_worker_survives_tick_exception(monkeypatch, caplog):
    class FlakyPipeline(Pipeline):
        def __init__(self):
            super().__init__("cp1")
            self.recovered = threading.Event()

        def tick(self):
            self.tick_count += 1
            if self.tick_count == 1:
                raise RuntimeError("transient audio error")
            self.recovered.set()

    clock_values = iter([0.0, 11.0, 22.0, 33.0, 44.0])
    monkeypatch.setattr(
        "vigil.runtime.manager.time.monotonic",
        lambda: next(clock_values, 55.0),
    )
    pipeline = FlakyPipeline()
    manager = _manager_with_workers([(Source("cp1"), pipeline)])

    with caplog.at_level(logging.INFO, logger="vigil.runtime.manager"):
        run_thread = _run_in_thread(manager, monkeypatch)
        try:
            assert pipeline.recovered.wait(timeout=2)
            assert "voice heartbeat" in caplog.text
            assert "voice processing failed" in caplog.text
        finally:
            manager.stop()
            run_thread.join(timeout=2)

    assert pipeline.tick_count >= 2
    assert not run_thread.is_alive()

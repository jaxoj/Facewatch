from vigil.runtime.manager import CameraManager


class DummyDispatcher:
    def start(self):
        pass

    def stop(self):
        pass


class DummyMatcher:
    def reload(self):
        pass


def test_stop_is_idempotent():
    class Source:
        camera_id = "cam"

        def stop(self):
            pass

    class Pipeline:
        pass

    class Runtime:
        def __init__(self):
            self.source = Source()
            self.pipeline = Pipeline()

    manager = CameraManager([Runtime()], DummyDispatcher(), DummyMatcher())
    manager.stop()
    manager.stop()

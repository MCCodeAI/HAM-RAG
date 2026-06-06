import threading
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple


TargetSpec = Tuple[Callable[[], Any], Callable[[], Optional[str]]]


class MilvusHeartbeatManager:
    """
    Keep Milvus Lite connections active with lightweight periodic requests.
    This helps reduce gRPC idle-PING bursts during long LLM generation waits.
    """

    def __init__(self, targets: Sequence[TargetSpec], interval_sec: float = 8.0):
        self._targets: List[TargetSpec] = list(targets)
        self._interval_sec = max(float(interval_sec), 1.0)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _heartbeat_once(self) -> None:
        for get_client, get_collection in self._targets:
            try:
                client = get_client()
                collection_name = get_collection()
                if client is None or not collection_name:
                    continue
                client.has_collection(collection_name)
            except Exception:
                # Keepalive should never interrupt main pipeline.
                continue

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._heartbeat_once()
            self._stop_event.wait(self._interval_sec)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

import itertools
import queue
import threading
import traceback
from concurrent.futures import Future, wait
from typing import NamedTuple


class JobCancelled(Exception):
    pass


class Event(NamedTuple):
    type: str      # progress | done | error | cancelled
    kind: str
    ticket: int
    payload: object

class JobContext:
    def __init__(self, events, kind, ticket, cancel, jobs):
        self._jobs = jobs
        self._events, self.kind, self.ticket, self._cancel = events, kind, ticket, cancel

    def run_pair(self, first, second):
        """Let an available worker take the second case, or run it here."""
        future = Future()

        def companion():
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(second())

            except BaseException as exc:
                future.set_exception(exc)
                self._cancel.set()

        self._jobs.put(companion)
        try:
            result = first()

        except Exception as exc:
            self._cancel.set()
            
            if not future.cancel():
                wait([future])
                if isinstance(exc, JobCancelled):
                    future.result()
            raise

        # Claim unstarted work instead of waiting for a busy pool.
        other = second() if future.cancel() else future.result()
        return result, other

    def progress(self, fraction: float, message: str = "") -> None:
        if self._cancel.is_set():
            raise JobCancelled
        self._events.put(Event("progress", self.kind, self.ticket, (fraction, message)))


class JobPool:
    """Two worker threads fed by one queue. Results come back through a second
    queue that the Tk thread drains with after(), so widgets are never touched
    from a worker."""

    def __init__(self, workers: int = 2):
        self._jobs = queue.Queue()
        self._events = queue.Queue()
        self._cancels = {}
        self._tickets = itertools.count(1)
        self._closed = False
        self._threads = [threading.Thread(target=self._loop, daemon=True) for _ in range(workers)]
        for t in self._threads:
            t.start()

    def submit(self, kind, fn, *args, supersede=True) -> int:
        if self._closed:
            raise RuntimeError("Job pool is closed")

        if supersede:
            self.cancel(kind)
        ticket = next(self._tickets)
        cancel = threading.Event()
        self._cancels.setdefault(kind, {})[ticket] = cancel
        self._jobs.put((kind, ticket, cancel, fn, args))
        return ticket

    def cancel(self, kind) -> None:
        for flag in self._cancels.get(kind, {}).values():
            flag.set()
        self._cancels.pop(kind, None)

    def cancel_all(self) -> None:
        for kind in list(self._cancels):
            self.cancel(kind)

    def drain(self) -> list[Event]:
        events, latest = [], {}
        while True:
            try:
                ev = self._events.get_nowait()
            except queue.Empty:
                break
        
            if ev.type == "progress":
                latest[(ev.kind, ev.ticket)] = ev

            else:
                self._cancels.get(ev.kind, {}).pop(ev.ticket, None)
                events.append(ev)

        return list(latest.values()) + events

    def shutdown(self) -> None:
        if self._closed:
            return

        self._closed = True
        self.cancel_all()

        for _ in self._threads:
            self._jobs.put(None)

        for thread in self._threads:
            thread.join()

        self.drain()

    def _loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            
            if callable(job):
                job()

            else:
                self._execute(*job)

            del job

    def _execute(self, kind, ticket, cancel, fn, args):
        try:
            if cancel.is_set():
                raise JobCancelled
            
            context = JobContext(self._events, kind, ticket, cancel, self._jobs)
            value = fn(context, *args)
            if cancel.is_set():
                raise JobCancelled
            
            event = Event("done", kind, ticket, value)
        except JobCancelled:
            event = Event("cancelled", kind, ticket, None)

        except Exception as exc:
            event = Event("error", kind, ticket, (exc, traceback.format_exc()))

        self._events.put(event)

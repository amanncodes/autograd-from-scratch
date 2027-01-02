"""One private workspace per browser, kept in memory.

A cookie holds a random id. Only the most recently used workspaces are kept, so
a busy public server cannot run out of memory.
"""

import secrets
import threading
from collections import OrderedDict

from .session import Session

COOKIE = "visitor"
MAX_VISITORS = 20


class Visitors:
    def __init__(self, limit=MAX_VISITORS):
        self.limit = limit
        self._states = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._states)

    def get(self, visitor_id):
        """(id, state). Unknown ids are never adopted; a new one is made."""
        with self._lock:
            if visitor_id in self._states:
                self._states.move_to_end(visitor_id)
                return visitor_id, self._states[visitor_id]
            new_id = secrets.token_urlsafe(24)
            self._states[new_id] = {
                "lock": threading.Lock(),
                "session": Session(),
                "csv": None,
                "lab": None,
                "siren": None,
                # The browser had a run that the server no longer holds.
                "expired": visitor_id is not None,
            }
            while len(self._states) > self.limit:
                self._states.popitem(last=False)
            return new_id, self._states[new_id]

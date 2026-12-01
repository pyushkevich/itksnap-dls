import gc
import os
import torch
import uuid
from collections import OrderedDict

PREPARED_SESSION_ID="prepared_session_id"

class SessionManager:
    """
    Sessions by id, least recently used first. Each session holds a model on
    the GPU, and clients don't always end their sessions (a crash, a closed
    laptop), so there are at most max_sessions: before a new one is made, the
    least recently used ones are ended. The limit can be set with the
    ITKSNAP_DLS_MAX_SESSIONS environment variable
    """

    def __init__(self, max_sessions=int(os.environ.get("ITKSNAP_DLS_MAX_SESSIONS", "3"))):
        self.sessions = OrderedDict()
        self.max_sessions = max_sessions

    def make_room(self):
        """End the least recently used sessions, so that one more fits"""
        ended = False
        while len(self.sessions) >= self.max_sessions:
            old_id, _ = self.sessions.popitem(last=False)
            print(f'Ended session {old_id}: there are more than {self.max_sessions} sessions')
            ended = True
        if ended:
            self.free_memory()

    def create_session(self, session_data, user_session_id=None):
        session_id = user_session_id if user_session_id is not None else str(uuid.uuid4())
        self.sessions[session_id] = session_data
        self.sessions.move_to_end(session_id)
        return session_id

    def get_session(self, session_id):
        s = self.sessions.get(session_id)
        if s is not None:
            self.sessions.move_to_end(session_id)
        return s

    def delete_session(self, session_id):
        if session_id in self.sessions:
            del self.sessions[session_id]
            self.free_memory()
            return True
        return False

    @staticmethod
    def free_memory():
        # Give the GPU memory of ended sessions back, rather than keeping it in
        # torch's cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

session_manager = SessionManager()  # Singleton instance

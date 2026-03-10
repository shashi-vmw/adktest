import asyncio
import logging
from typing import Any, Optional
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService
from google.adk.sessions.session import Session
from vertexai._genai import _agent_engines_utils
from typing_extensions import override

logger = logging.getLogger('google_adk.custom')

class FastVertexAiSessionService(VertexAiSessionService):
    """
    A custom VertexAiSessionService that uses a faster polling interval 
    for session creation.
    """

    @override
    async def create_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: Optional[dict[str, Any]] = None,
        session_id: Optional[str] = None,
        **kwargs: Any,
    ) -> Session:
        
        # Monkeypatch the polling interval in the vertexai SDK utility
        # The default is 0.5 or 10 depending on the method. 
        # We want it much faster for low latency.
        
        original_await_async = _agent_engines_utils._await_async_operation
        
        async def fast_await_async(*args, **kwargs):
            # Force poll interval to 0.1 seconds
            kwargs['poll_interval_seconds'] = 0.1
            return await original_await_async(*args, **kwargs)
        
        try:
            _agent_engines_utils._await_async_operation = fast_await_async
            logger.info("Using FastVertexAiSessionService with 0.1s polling interval.")
            
            # Call the original implementation which will now use our fast_await_async
            return await super().create_session(
                app_name=app_name,
                user_id=user_id,
                state=state,
                session_id=session_id,
                **kwargs
            )
        finally:
            # Always restore the original function
            _agent_engines_utils._await_async_operation = original_await_async

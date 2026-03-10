import asyncio
import time
import logging
from google.adk.sessions.session import Session
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService
from google.adk.events.event import Event
from google.adk.runners import types

# Suppress warnings
logging.basicConfig(level=logging.ERROR)

async def persist_to_vertex(in_memory_session: Session, vertex_service: VertexAiSessionService):
    """
    Utility to migrate an In-Memory session to Vertex AI.
    """
    print(f"--- Persisting Session {in_memory_session.id} to Vertex AI ---")
    
    # 1. Create the base session in Vertex AI
    vertex_session = await vertex_service.create_session(
        app_name=in_memory_session.app_name,
        user_id=in_memory_session.user_id,
        state=in_memory_session.state
    )
    
    print(f"New Vertex Session Created: {vertex_session.id}")
    
    # 2. Replay/Append all events to the new Vertex session
    for event in in_memory_session.events:
        print(f"Appending event: {event.id} ({event.author})")
        await vertex_service.append_event(vertex_session, event)
        
    return vertex_session

async def test_migration():
    PROJECT = "shashirr01"
    ENGINE_ID = "5517475792017162240"
    
    # 1. Create a fake interaction in memory
    mem_service = InMemorySessionService()
    mem_session = await mem_service.create_session(app_name=ENGINE_ID, user_id="test-user-shashi")
    
    # Add a dummy user event
    dummy_event = Event(
        id=f"evt-{int(time.time())}",
        invocation_id=f"inv-{int(time.time())}",
        author="USER",
        content=types.Content(parts=[types.Part(text="Hello from memory!")])
    )
    await mem_service.append_event(mem_session, dummy_event)
    
    print(f"In-Memory Session has {len(mem_session.events)} events.")

    # 2. Persist it to Vertex AI
    vertex_service = VertexAiSessionService(
        project=PROJECT,
        location="us-central1",
        agent_engine_id=ENGINE_ID
    )
    
    try:
        new_session = await persist_to_vertex(mem_session, vertex_service)
        print(f"\nSUCCESS! Session persisted to Vertex AI.")
        print(f"Session ID: {new_session.id}")
    except Exception as e:
        print(f"Migration Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_migration())

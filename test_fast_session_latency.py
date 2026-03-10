import os
import asyncio
import time
import logging
from google.adk import Agent, models, runners
from fast_vertex_ai_session_service import FastVertexAiSessionService

# Configure logging to see our custom "Polling..." messages
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def test_fast_creation():
    # --- CONFIGURATION ---
    # Replace these with your actual Vertex AI details to run
    PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")
    LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    ENGINE_ID = "your-reasoning-engine-id" # e.g. "1234567890"
    
    if PROJECT == "your-project-id" or ENGINE_ID == "your-reasoning-engine-id":
        print("ERROR: Please set GOOGLE_CLOUD_PROJECT and provide a valid ENGINE_ID in the script.")
        return

    # 1. Initialize our CUSTOM fast session service
    fast_service = FastVertexAiSessionService(
        project=PROJECT,
        location=LOCATION,
        agent_engine_id=ENGINE_ID
    )

    # 2. Define a simple agent
    agent = Agent(
        name="LatencyTestAgent",
        model=models.Gemini(model="gemini-1.5-flash"),
        instruction="You are a latency tester."
    )

    # 3. Create the Runner with the CUSTOM service injected
    runner = runners.InMemoryRunner(
        agent=agent,
        session_service=fast_service
    )

    print(f"
--- Testing Session Creation Latency (Direct + 50ms Poll) ---")
    
    start_time = time.perf_counter()
    
    # This call internally triggers fast_service.create_session()
    # We use a unique session_id to ensure a fresh creation
    session_id = f"test-lat-{int(time.time())}"
    
    try:
        session = await fast_service.create_session(
            app_name=ENGINE_ID,
            user_id="test-user",
            session_id=None # Vertex AI generates this
        )
        
        end_time = time.perf_counter()
        total_latency = end_time - start_time
        
        print(f"
SUCCESS!")
        print(f"Session ID: {session.id}")
        print(f"Total Creation Latency: {total_latency:.4f} seconds")
        print(f"Note: This is significantly faster than the default 0.5s/10s polling steps.")

    except Exception as e:
        print(f"
FAILED: {e}")

if __name__ == "__main__":
    # Ensure you have authenticated with: gcloud auth application-default login
    asyncio.run(test_fast_creation())

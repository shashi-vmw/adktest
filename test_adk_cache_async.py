import os
import time
import asyncio
import logging
from google.adk import Agent, models, runners, apps
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.runners import types

# Enable ADK logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("google_adk")

async def test_cache_async():
    # 1. Define the Gemini model
    gemini_model = models.Gemini(model="gemini-2.5-flash")

    # 2. Initialize the Agent
    agent = Agent(
        name="CacheAgent",
        model=gemini_model,
        instruction="You are a helpful assistant. I will provide a very large context."
    )

    # 3. Define the App with ContextCacheConfig
    cache_config = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=600,
        min_tokens=10  # Set low for test
    )

    app = apps.App(
        name="CacheTestApp",
        root_agent=agent,
        context_cache_config=cache_config
    )

    # 4. Use InMemoryRunner
    runner = runners.InMemoryRunner(app=app)
    runner.auto_create_session = True

    # Repeated context to exceed token thresholds
    base_context = "This is important context about the history of artificial intelligence. It was founded in 1956 at Dartmouth College. "
    large_context = base_context * 50 
    
    prompt1 = f"{large_context} When was AI founded?"
    prompt2 = "Where did the founding take place?"
    prompt3 = "Wait, tell me one more time, when and where was it founded?"

    print("Starting Async ADK Runner with Context Caching (gemini-2.5-flash)...\n")

    session_id = f"cache_session_async_{int(time.time())}"

    async def run_interaction(prompt):
        print(f"\n--- Sending Message: {prompt[:50]}... ---")
        agen = runner.run_async(
            user_id="test_user",
            session_id=session_id,
            new_message=types.Content(parts=[types.Part(text=prompt)])
        )
        
        final_text = ""
        async for event in agen:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        final_text = part.text
            
            if event.usage_metadata:
                 print(f"Usage: Prompt={event.usage_metadata.prompt_token_count}, "
                       f"Cached={event.usage_metadata.cached_content_token_count or 0}, "
                       f"Total={event.usage_metadata.total_token_count}")
                 
        return final_text

    try:
        # Turn 1
        await run_interaction(prompt1)
        await asyncio.sleep(5)
        
        # Turn 2
        await run_interaction(prompt2)
        await asyncio.sleep(5)

        # Turn 3
        await run_interaction(prompt3)

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_cache_async())

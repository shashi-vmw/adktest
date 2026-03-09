import os
import time
import asyncio
import logging
from google.adk import Agent, models, runners, apps
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.runners import types

# Disable verbose logging
logging.basicConfig(level=logging.WARNING)

async def test_cache_performance():
    gemini_model = models.Gemini(model="gemini-2.5-flash")
    agent = Agent(
        name="PerfAgent",
        model=gemini_model,
        instruction="You are a helpful assistant."
    )

    cache_config = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=600,
        min_tokens=10 
    )

    app = apps.App(
        name="PerfApp",
        root_agent=agent,
        context_cache_config=cache_config
    )

    runner = runners.InMemoryRunner(app=app)
    runner.auto_create_session = True

    # Moderate context size
    base_context = "The quick brown fox jumps over the lazy dog. " * 100
    large_context = base_context * 5
    
    prompts = [
        f"{large_context} List the animals mentioned.",
        "What color was the fox?",
        "What was the dog doing?",
        "Repeat the animals mentioned."
    ]

    print(f"Starting Performance Test with gemini-2.5-flash (Approx {len(large_context)//4} tokens context)...\n")
    print(f"{'Turn':<5} | {'Latency (s)':<12} | {'Prompt':<8} | {'Cached':<8} | {'% Cached':<10}")
    print("-" * 55)

    session_id = f"perf_session_{int(time.time())}"

    for i, prompt in enumerate(prompts):
        start_time = time.perf_counter()
        
        agen = runner.run_async(
            user_id="perf_user",
            session_id=session_id,
            new_message=types.Content(parts=[types.Part(text=prompt)])
        )
        
        usage = None
        async for event in agen:
            if event.usage_metadata:
                usage = event.usage_metadata
        
        end_time = time.perf_counter()
        latency = end_time - start_time
        
        if usage:
            prompt_tokens = usage.prompt_token_count
            cached_tokens = usage.cached_content_token_count or 0
            cache_percent = (cached_tokens / prompt_tokens * 100) if prompt_tokens > 0 else 0
            
            print(f"{i+1:<5} | {latency:<12.4f} | {prompt_tokens:<8} | {cached_tokens:<8} | {cache_percent:<9.1f}%")
        else:
            print(f"{i+1:<5} | {latency:<12.4f} | {'N/A':<8} | {'N/A':<8} | {'N/A':<10}")
        
        await asyncio.sleep(5)

if __name__ == "__main__":
    asyncio.run(test_cache_performance())

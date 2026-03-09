import os
from google.adk import Agent, models, runners
from google.adk.tools.function_tool import FunctionTool
from google.adk.runners import types
from pydantic import BaseModel

# 1. Define the weather function
def get_weather(location: str) -> str:
    """Returns the weather in a given location."""
    print(f"--- [ADK Tool] Calling get_weather for {location} ---")
    return f"The weather in {location} is 25C and Sunny."

# 2. Define the response schema
class Recipe(BaseModel):
    recipe_name: str
    ingredients: list[str]
    prep_time: str

# 3. Initialize the Gemini model
gemini_model = models.Gemini(model="gemini-2.5-flash")

# 4. Initialize the Agent
agent = Agent(
    name="PastaAgent",
    model=gemini_model,
    instruction="You are a helpful assistant. Use tools if needed. Always return the recipe in the requested JSON schema.",
    tools=[FunctionTool(get_weather)],
    output_schema=Recipe
)

# 5. Run using InMemoryRunner
runner = runners.InMemoryRunner(agent=agent)
runner.auto_create_session = True

prompt = "I'm in San Francisco. What's the weather like? Also, give me a quick pasta recipe based on the mood of the weather."

print("Starting ADK Runner...")
try:
    events = runner.run(
        user_id="test_user",
        session_id="test_session",
        new_message=types.Content(parts=[types.Part(text=prompt)])
    )
    
    final_response = ""
    for event in events:
        # Check if event has content and parts
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    final_response = part.text
                if part.function_call:
                    print(f"DEBUG: Tool call detected: {part.function_call.name}")

    print("\nFinal Response from ADK:")
    print(final_response)
    
    if final_response:
        # Verify it matches the schema
        recipe = Recipe.model_validate_json(final_response)
        print("\nValidated Recipe Name:", recipe.recipe_name)
        print("Ingredients:", recipe.ingredients)
    else:
        print("\nNo response text found in events.")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

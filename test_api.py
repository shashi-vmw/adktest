import os
from google import genai
from google.genai import types
from pydantic import BaseModel

# Initialize the client
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

# Define a function for the tool
def get_weather(location: str):
    """Returns the weather in a given location."""
    print(f"--- Calling get_weather for {location} ---")
    return {"location": location, "temperature": "25C", "condition": "Sunny"}

# Define a Pydantic model for the structured response schema
class Recipe(BaseModel):
    recipe_name: str
    ingredients: list[str]
    prep_time: str

# Define the tool
tools = [get_weather]

prompt = "I'm in San Francisco. What's the weather like? Also, give me a quick pasta recipe based on the mood of the weather."

try:
    print("Sending request to Gemini (2.5 Flash)...")
    
    # Since gemini-2.5-flash currently has issues combining tools and response_schema 
    # in one go with automatic function calling, we'll do it in steps using a chat.
    
    chat = client.chats.create(
        model='gemini-2.5-flash',
        config=types.GenerateContentConfig(
            tools=tools
        )
    )
    
    # First, get the weather (the SDK will handle the function call and response automatically)
    response = chat.send_message(prompt)
    
    # Now that the tool has been called, request the structured output
    # We'll ask it to format the previous recipe suggestion into JSON
    json_prompt = "Now provide the recipe details in JSON format according to this schema: recipe_name, ingredients, prep_time."
    
    response = chat.send_message(
        json_prompt,
        config=types.GenerateContentConfig(
            response_mime_type='application/json',
            response_schema=Recipe
        )
    )
    
    print("\nFinal Structured Response:")
    print(response.text)
    
    # Verify it matches the schema
    recipe = Recipe.model_validate_json(response.text)
    print("\nValidated Recipe Name:", recipe.recipe_name)

except Exception as e:
    print(f"Error: {e}")

from dotenv import load_dotenv
from openai import OpenAI
import os
import json

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather_data",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, e.g. San Francisco"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    }
                },
                "required": ["location"]
            }
        }
    }
]




def get_weather_data(location, unit="celsius"):
    """Simulate weather API call"""
    return {
        "location": location,
        "temperature": 22,
        "unit": unit,
        "condition": "sunny"
    }


available_functions = {
    "get_weather_data": get_weather_data,
}

messages = [{"role": "user", "content": "What's the weather in Paris?"}]

response = client.chat.completions.create(
    model="gpt-5-nano",
    messages=messages,
    tools= tools,
    tool_choice="auto"
)
# json_string = json.dumps(response, indent=2)
response_json = response.model_dump_json()


print(response_json)
print(f"first choices: {response.choices[0].message}")

response_message = response.choices[0].message
messages.append(response_message)

if response_message.tool_calls:
    for tool_call in response_message.tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)

        print(f"Calling function: {function_name}")
        print(f"With args: {function_args}")

        function_response = available_functions[function_name](**function_args)

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": function_name,
            "content": json.dumps(function_response)
        })

    final_response = client.chat.completions.create(
        model="gpt-5-nano",
        messages=messages
    )

    print("\nFinal response:")
    print(final_response.choices[0].message.content)

# if response.choices[0].message.tool_calls:
#     tool_call = response.choices[0].message.tool_calls[0]
#     print(f"\nModel wants to call: {tool_call.function.name}")
#     print(f"With arguments: {tool_call.function.arguments}")

# print(dir(response))

# print(response.output_text)
# print(response.output[1].content[0].text)
# print(json_string)
import argparse
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read and return the content of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "Path to a file to read"
                            }
                        },
                        "required": ["file_path"]
                    }
                }
            }
        ]
    )

    choices = chat.get("choices", None)
    if not choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    # You can use print statements as follows for debugging, they'll be visible when running tests.
    print("Logs from your program will appear here!", file=sys.stderr)

    first_choice = choices[0]

    print(first_choice.message.content)

    tools = {"Read": read}
    tool_calls = first_choice.get("tool_calls", None)
    for tool_call in tool_calls:
        tool_type = tool_call.get("type", None)
        if tool_type == "function":
            function = tool_call.get("function", None)
            if function:
                name = tool_call.get("name", None)
                args = json.loads(tool_call.get("arguments", None))
                tools[name](**args)


def read(file_path: str):
    with open(file_path, "r") as f:
        return f.read()


if __name__ == "__main__":
    main()

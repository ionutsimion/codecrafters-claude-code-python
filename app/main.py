import argparse
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def read(file_path: str):
    result = None

    with open(file_path, "r") as f:
        result = f.read()

    return result


read_tool = {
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


tools_mapping = {"Read": read}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [{"role": "user", "content": args.p}]
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[read_tool]
        )

        choices = chat.choices
        if not choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        print("Logs from your program will appear here!", file=sys.stderr)

        if not choices[0].message.tool_calls or len(choices[0].message.tool_calls) == 0:
            break

        tool_call = choices[0].message.tool_calls[0]

        if tool_call.function:

            result = tools_mapping[tool_call.function.name](**json.loads(tool_call.function.arguments))

            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments
                        }
                    }
                ]
            })

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

        else:

            print(choices[0].message.content)

            break

    return 0


if __name__ == "__main__":
    main()

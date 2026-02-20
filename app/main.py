import argparse
import os
import json
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def read(file_path: str) -> str | None:
    result = None

    with open(file_path, "r") as f:
        result = f.read()

    return result


def write(file_path: str, content: str) -> str:
    with open(file_path, "w") as f:
        f.write(content)

    return "Ok"


def bash(command: str) -> str:
    result = subprocess.run(command.split(' '), capture_output=True)
    if result.returncode == 0:
        return result.stdout.decode("utf-8")

    return result.stderr.decode("utf-8")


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

write_tool = {
    "type": "function",
    "function": {
        "name": "Write",
        "description": "Write content to a file",
        "parameters": {
            "type": "object",
            "required": ["file_path", "content"],
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to"
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file"
                }
            }
        }
    }
}

bash_tool = {
    "type": "function",
    "function": {
        "name": "Bash",
        "description": "Execute a shell command",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command to execute"
                }
            }
        }
    }
}


tools_mapping = {"Read": read, "Write": write, "Bash": bash}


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
            tools=[read_tool, write_tool, bash_tool]
        )

        choices = chat.choices
        if not choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        if not choices[0].message.tool_calls or len(choices[0].message.tool_calls) == 0:

            messages.append({
                "role": "assistant",
                "content": choices[0].message.content
            })

            break

        tool_call = choices[0].message.tool_calls[0]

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

        if tool_call.function:

            print(tool_call.function.name, tool_call.function.arguments)
            result = tools_mapping[tool_call.function.name](**json.loads(tool_call.function.arguments))

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

        else:

            break

    print(messages[-1]["content"])

    return 0


if __name__ == "__main__":
    main()

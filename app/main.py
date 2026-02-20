import argparse
import os
import json
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


class FunctionTool:
    def __init__(self, /, *, name: str, description: str, parameters: list[tuple[str, str]], function):

        self.definition = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [parameter for parameter, _ in parameters]
                }
            }
        }

        function_parameters = self.definition["function"]["parameters"]["properties"]
        for parameter, description in parameters:
            function_parameters.update({
                parameter: {
                    "type": "string",
                    "description": description
                }
            })

        self.function = function


def read(file_path: str) -> str:

    with open(file_path, "r") as f:
        result = f.read()

    return result


def write(file_path: str, content: str) -> str:

    with open(file_path, "w") as f:
        f.write(content)

    return content


def bash(command: str) -> str:

    result = subprocess.run(command.split(), capture_output=True)

    if result.returncode == 0:
        return result.stdout.decode("utf-8")

    return result.stderr.decode("utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    tool_definitions = {
        "Read": FunctionTool(name="Read",
                             description="Read and return the content of a file",
                             parameters=[("file_path", "Path to a file to read")],
                             function=read),
        "Write": FunctionTool(name="Write",
                              description="Write content to a file",
                              parameters=[("file_path", "Path to the file to write"),
                                          ("content", "Content to write")],
                              function=write),
        "Bash": FunctionTool(name="Bash",
                             description="Execute a shell command",
                             parameters=[("command", "Command to execute")],
                             function=bash)
    }
    tools = [tool.definition for tool in tool_definitions.values()]

    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools
        )

        choices = chat.choices
        if not choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = choices[0].message
        content = None
        tool_call = None
        tool_calls_record = None

        if not message.tool_calls:

            content = message.content

        else:

            tool_call = message.tool_calls[0]

            tool_calls_record = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
            ]

        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls_record
        })

        if tool_call:

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_definitions[tool_call.function.name].function(**json.loads(tool_call.function.arguments))
            })

        else:

            break

    print(messages[-1]["content"])

    return 0


if __name__ == "__main__":
    main()

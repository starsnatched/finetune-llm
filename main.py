from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_CONFIG_PATH = "configs/tool_calling_grpo.yaml"
SIMULATED_LETTA_TOOLS = {
    "memory",
    "archival_memory_insert",
    "archival_memory_search",
    "conversation_search",
    "file_search",
    "file_read",
    "web_search",
}
DEFAULT_SIMULATED_LETTA_TOOLS = frozenset(SIMULATED_LETTA_TOOLS)
DEFAULT_LETTA_SYSTEM_PROMPT = """<base_instructions>
You are a helpful self-improving agent with advanced memory and file system capabilities.
You have memory blocks that are always in context and external memory that can be searched with tools.
Use tools when they are needed, avoid unnecessary tools, and provide a useful response after tool execution.
</base_instructions>"""


@dataclass(frozen=True)
class BinaryRewardConfig:
    reward: float = 1.0
    punishment: float = -1.0


@dataclass(frozen=True)
class LettaRewardConfig:
    max_steps: int | None = None
    include_return_message_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class InteractiveConfig:
    enabled: bool = True
    max_rewarded_turns: int = 11
    system_prompt: str | None = None


@dataclass(frozen=True)
class SimulatedLettaConfig:
    memory_blocks: dict[str, str]
    default_tool_output: str
    extra_tools: dict[str, str] | None = None
    archival_memory: tuple[str, ...] = ()
    files: dict[str, str] | None = None
    web_results: dict[str, str] | None = None
    tool_response_mode: str = "operator"
    operator_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class MergeConfig:
    enabled: bool = True
    output_dir: str | None = None
    dtype: str = "auto"
    safe_serialization: bool = True


@dataclass
class RewardDecision:
    reward: float
    correct: bool
    next_question: str | None = None
    tool_outputs: list[dict[str, Any]] | None = None
    tool_calls: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class PromptScenario:
    question: str
    expected_tools: tuple[str, ...]
    response_keywords: tuple[str, ...] = ()
    expected_memory_contains: tuple[str, ...] = ()
    logical: bool = False


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).expanduser().open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


def require_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Missing required mapping: {key}")
    return value


def get_config_path() -> str:
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python main.py [path/to/config.yaml]")
    return (
        sys.argv[1]
        if len(sys.argv) == 2
        else os.getenv("FINETUNE_CONFIG", DEFAULT_CONFIG_PATH)
    )


def normalize_completion(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for message in completion:
            if isinstance(message, dict):
                content = message.get("content")
                if content:
                    parts.append(str(content))
                if message.get("tool_calls"):
                    parts.append(
                        json.dumps(
                            {"tool_calls": message["tool_calls"]}, sort_keys=True
                        )
                    )
            else:
                parts.append(str(message))
        return "\n".join(parts)
    return str(completion)


def normalize_prompt(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        rendered = []
        for message in prompt:
            if isinstance(message, dict):
                role = message.get("role", "message")
                content = message.get("content", "")
                rendered.append(f"{role}: {content}")
            else:
                rendered.append(str(message))
        return "\n".join(rendered)
    return str(prompt)


def as_messages(prompt: Any) -> list[dict[str, str]]:
    if isinstance(prompt, list):
        messages: list[dict[str, str]] = []
        for message in prompt:
            if isinstance(message, dict):
                messages.append(
                    {
                        "role": str(message.get("role", "user")),
                        "content": str(message.get("content", "")),
                    }
                )
            else:
                messages.append({"role": "user", "content": str(message)})
        return messages
    return [{"role": "user", "content": normalize_prompt(prompt)}]


def as_letta_message_create(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": message["role"], "content": message["content"]} for message in messages
    ]


def extract_tool_calls(completion_text: str) -> list[dict[str, Any]]:
    tool_calls: list[dict[str, Any]] = []

    for match in re.finditer(
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", completion_text, flags=re.DOTALL
    ):
        parsed = parse_json_object(match.group(1))
        if parsed:
            tool_calls.append(parsed)

    parsed_whole = parse_json_object(completion_text)
    if isinstance(parsed_whole, dict):
        raw_calls = parsed_whole.get("tool_calls")
        if isinstance(raw_calls, list):
            tool_calls.extend(call for call in raw_calls if isinstance(call, dict))
        elif parsed_whole.get("name") or parsed_whole.get("function"):
            tool_calls.append(parsed_whole)

    return dedupe_tool_calls(tool_calls)


def parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def dedupe_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for call in tool_calls:
        key = json.dumps(call, sort_keys=True)
        if key not in seen:
            seen.add(key)
            deduped.append(call)
    return deduped


def tool_call_name(tool_call: dict[str, Any]) -> str | None:
    if isinstance(tool_call.get("name"), str):
        return tool_call["name"]
    function = tool_call.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return function["name"]
    return None


def strip_tool_call_markup(completion_text: str) -> str:
    text = re.sub(
        r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", completion_text, flags=re.DOTALL
    )
    parsed = parse_json_object(text.strip())
    if parsed and ("tool_calls" in parsed or "name" in parsed or "function" in parsed):
        return ""
    return text.strip()


def tool_call_arguments(tool_call: dict[str, Any]) -> dict[str, Any]:
    if isinstance(tool_call.get("arguments"), dict):
        return tool_call["arguments"]
    if isinstance(tool_call.get("arguments"), str):
        try:
            parsed = json.loads(tool_call["arguments"])
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    function = tool_call.get("function")
    if isinstance(function, dict):
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
    return {}


class SimulatedLettaEnvironment:
    def __init__(self, config: SimulatedLettaConfig) -> None:
        self.memory_blocks = dict(config.memory_blocks)
        self.archival_memory = list(config.archival_memory)
        self.files = dict(config.files or {})
        self.web_results = dict(config.web_results or {})
        self.default_tool_output = config.default_tool_output
        self.extra_tools = dict(config.extra_tools or {})
        self.tool_response_mode = config.tool_response_mode
        self.operator_tools = set(config.operator_tools)
        self.conversation_history: list[dict[str, str]] = []

    def reset_agent(self, memory_blocks: dict[str, str], extra_tools: dict[str, str]) -> None:
        self.memory_blocks = dict(memory_blocks)
        self.extra_tools = dict(extra_tools)
        self.archival_memory = []
        self.conversation_history = []

    def clone(self) -> SimulatedLettaEnvironment:
        clone = SimulatedLettaEnvironment(
            SimulatedLettaConfig(
                memory_blocks=dict(self.memory_blocks),
                archival_memory=tuple(self.archival_memory),
                files=dict(self.files),
                web_results=dict(self.web_results),
                default_tool_output=self.default_tool_output,
                extra_tools=dict(self.extra_tools),
                tool_response_mode=self.tool_response_mode,
                operator_tools=tuple(self.operator_tools),
            )
        )
        clone.conversation_history = list(self.conversation_history)
        return clone

    def render_system_prompt(self, configured_prompt: str | None = None) -> str:
        blocks = "\n".join(
            f'<memory_block label="{label}">\n{value}\n</memory_block>'
            for label, value in self.memory_blocks.items()
        )
        prompt = configured_prompt or DEFAULT_LETTA_SYSTEM_PROMPT
        return f"{prompt}\n\n<memory_blocks>\n{blocks}\n</memory_blocks>"

    def execute_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._execute_tool_calls(tool_calls, prompt_operator=True)

    def preview_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._execute_tool_calls(tool_calls, prompt_operator=False)

    def _execute_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        prompt_operator: bool,
    ) -> list[dict[str, Any]]:
        outputs = []
        for index, tool_call in enumerate(tool_calls):
            name = tool_call_name(tool_call) or "unknown_tool"
            outputs.append(
                {
                    "role": "tool",
                    "name": name,
                    "tool_call_id": str(tool_call.get("tool_call_id", f"call_{index}")),
                    "content": self.execute_tool(
                        name,
                        tool_call_arguments(tool_call),
                        prompt_operator=prompt_operator,
                    ),
                }
            )
        return outputs

    def execute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        prompt_operator: bool = True,
    ) -> str:
        generated_output = self.generated_tool_output(
            name, arguments, prompt_operator=prompt_operator
        )
        if prompt_operator and self.should_prompt_operator(name):
            return self.prompt_operator_for_tool_output(name, arguments, generated_output)
        return generated_output

    def generated_tool_output(
        self,
        name: str,
        arguments: dict[str, Any],
        prompt_operator: bool = True,
    ) -> str:
        if name == "memory":
            return self.memory(arguments)
        if name == "archival_memory_insert":
            return self.archival_memory_insert(arguments)
        if name == "archival_memory_search":
            return self.archival_memory_search(arguments)
        if name == "conversation_search":
            return self.conversation_search(arguments)
        if name == "file_search":
            return self.file_search(arguments)
        if name == "file_read":
            return self.file_read(arguments)
        if name == "web_search":
            return self.web_search(arguments)
        if name in self.extra_tools:
            if not prompt_operator:
                return f"Extra tool {name} selected; live output is provided only when the completion is rewarded."
            return self.prompt_operator_for_extra_tool_output(name, arguments)
        return f"Unknown tool: {name}"

    def should_prompt_operator(self, name: str) -> bool:
        if self.tool_response_mode == "auto":
            return False
        if self.tool_response_mode not in {"operator", "operator_with_default"}:
            raise ValueError("simulated_letta.tool_response_mode must be auto, operator, or operator_with_default")
        return not self.operator_tools or name in self.operator_tools or name in self.extra_tools

    def prompt_operator_for_tool_output(
        self,
        name: str,
        arguments: dict[str, Any],
        generated_output: str,
    ) -> str:
        if not sys.stdin.isatty():
            raise RuntimeError(
                f"Tool {name!r} requires a live operator response in operator mode."
            )

        print("\n[simulated Letta tool call]")
        print(f"tool: {name}")
        print(f"arguments: {json.dumps(arguments, indent=2, sort_keys=True)}")
        print(f"suggested output: {generated_output}")
        print("Enter tool response. Submit an empty line to accept the suggested output.")
        response = input("> ").strip()
        return response or generated_output

    def prompt_operator_for_extra_tool_output(self, name: str, arguments: dict[str, Any]) -> str:
        if not sys.stdin.isatty():
            raise RuntimeError(f"Extra tool {name!r} requires a live operator response.")

        print("\n[simulated Letta extra tool]")
        print(f"tool: {name}")
        print(f"description: {self.extra_tools[name]}")
        print(f"arguments: {json.dumps(arguments, indent=2, sort_keys=True)}")
        response = input("tool output> ").strip()
        if not response:
            raise RuntimeError(f"Extra tool {name!r} requires a tool output.")
        return response

    def memory(self, arguments: dict[str, Any]) -> str:
        action = str(arguments.get("action", arguments.get("operation", "read"))).lower()
        label = str(arguments.get("label", arguments.get("block_label", "human")))
        if action in {"read", "get"}:
            return self.memory_blocks.get(label, f"No memory block found for {label}.")
        if action in {"insert", "append"}:
            text = str(arguments.get("text", arguments.get("content", arguments.get("new_str", ""))))
            current = self.memory_blocks.get(label, "")
            self.memory_blocks[label] = f"{current}\n{text}".strip()
            return f"Updated memory block {label}: appended {text}"
        if action in {"replace", "update"}:
            old_text = str(arguments.get("old_text", arguments.get("old_str", "")))
            new_text = str(arguments.get("new_text", arguments.get("new_str", arguments.get("text", ""))))
            current = self.memory_blocks.get(label, "")
            self.memory_blocks[label] = current.replace(old_text, new_text, 1) if old_text in current else new_text
            return f"Updated memory block {label}: {self.memory_blocks[label]}"
        if action in {"rethink", "rewrite"}:
            new_memory = str(arguments.get("new_memory", arguments.get("text", "")))
            self.memory_blocks[label] = new_memory
            return f"Rewrote memory block {label}: {new_memory}"
        return f"Unsupported memory action: {action}"

    def archival_memory_insert(self, arguments: dict[str, Any]) -> str:
        content = str(arguments.get("content", arguments.get("text", ""))).strip()
        if not content:
            return "No archival memory inserted: missing content."
        self.archival_memory.append(content)
        return f"Inserted archival memory: {content}"

    def archival_memory_search(self, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query", "")).lower()
        matches = [memory for memory in self.archival_memory if any(term in memory.lower() for term in query.split())]
        if not matches:
            matches = self.archival_memory[:3]
        return json.dumps({"query": query, "results": matches[: int(arguments.get("top_k", 3))]})

    def conversation_search(self, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query", "")).lower()
        matches = [
            message
            for message in self.conversation_history
            if query in message.get("content", "").lower()
            or any(term in message.get("content", "").lower() for term in query.split())
        ]
        return json.dumps({"query": query, "results": matches[: int(arguments.get("top_k", 3))]})

    def file_search(self, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query", "")).lower()
        matches = [path for path, content in self.files.items() if query in path.lower() or query in content.lower()]
        return json.dumps({"matches": matches})

    def file_read(self, arguments: dict[str, Any]) -> str:
        path = str(arguments.get("path", arguments.get("file_path", "")))
        return self.files.get(path, f"File not found: {path}")

    def web_search(self, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query", "")).lower()
        for key, result in self.web_results.items():
            if key.lower() in query or query in key.lower():
                return result
        return self.default_tool_output

    def memory_contains_all(self, expected: tuple[str, ...]) -> bool:
        if not expected:
            return True
        haystack = "\n".join(list(self.memory_blocks.values()) + self.archival_memory).lower()
        return all(item.lower() in haystack for item in expected)


class InteractiveConversationController:
    def __init__(
        self,
        scenarios: list[PromptScenario],
        interactive_config: InteractiveConfig,
        environment: SimulatedLettaEnvironment,
    ) -> None:
        if not scenarios:
            raise ValueError(
                "Interactive training requires at least one generated prompt scenario"
            )
        self.scenarios = scenarios
        self.config = interactive_config
        self.environment = environment
        self.scenario_index = 0
        self.history: list[dict[str, str]] = []
        self.current_scenario = self.scenarios[self.scenario_index]
        self.current_question = self.current_scenario.question
        self.rewarded_turns = 0

    def examples(self) -> Iterable[dict[str, Any]]:
        while True:
            yield {
                "prompt": self.current_prompt(),
                "expected_tools": list(self.current_scenario.expected_tools),
                "response_keywords": list(self.current_scenario.response_keywords),
            }

    def current_prompt(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        messages.append({"role": "system", "content": self.environment.render_system_prompt(self.config.system_prompt)})
        messages.extend(self.history)
        messages.append({"role": "user", "content": self.current_question})
        return messages

    def apply_reward(self, completion_text: str, decision: RewardDecision) -> None:
        if not decision.correct:
            return

        self.history.append({"role": "user", "content": self.current_question})
        committed_outputs = self.environment.execute_tool_calls(decision.tool_calls or [])
        for tool_output in committed_outputs:
            self.history.append({"role": "tool", "content": f"{tool_output['name']}: {tool_output['content']}"})
        self.history.append({"role": "assistant", "content": completion_text})
        self.environment.conversation_history = list(self.history)
        self.rewarded_turns += 1

        if self.rewarded_turns >= self.config.max_rewarded_turns:
            self.start_next_conversation()
            return

        self.current_scenario = self.next_scenario()

    def apply_punishment(self) -> None:
        return

    def start_next_conversation(self) -> None:
        self.environment.reset_agent(
            memory_blocks=prompt_operator_for_memory_blocks(),
            extra_tools=prompt_operator_for_extra_tools(),
        )
        self.current_scenario = self.next_scenario()
        self.current_question = self.current_scenario.question
        self.rewarded_turns = 0
        self.history = []

    def next_scenario(self) -> PromptScenario:
        live_scenario = prompt_operator_for_live_task(self.environment.extra_tools)
        if live_scenario:
            self.current_question = live_scenario.question
            return live_scenario
        raise RuntimeError("Interactive fine-tuning requires the operator to provide the next live task.")


def prompt_operator_for_live_task(extra_tools: dict[str, str] | None = None) -> PromptScenario:
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive fine-tuning requires a TTY operator; no fallback tasks or templates are available.")

    print("\n[live fine-tuning task]")
    print("Write a natural user prompt. Do not mention tools or tool-use instructions.")
    question = input("user prompt> ").strip()
    if not question:
        raise RuntimeError("A live natural user prompt is required.")

    available_tools = set(DEFAULT_SIMULATED_LETTA_TOOLS) | set(extra_tools or {})
    print(f"Supported hidden tools: {', '.join(sorted(available_tools))}")
    print("Enter expected tool names as a comma-separated list.")
    expected_tools = tuple(
        item.strip()
        for item in input("expected tools> ").split(",")
        if item.strip()
    )
    unknown_tools = set(expected_tools) - available_tools
    if unknown_tools:
        raise ValueError(f"Unknown expected tools: {sorted(unknown_tools)}")

    print("Optional response keywords, comma-separated. Press Enter for none.")
    response_keywords = tuple(
        item.strip()
        for item in input("response keywords> ").split(",")
        if item.strip()
    )
    print("Optional memory side-effect strings, comma-separated. Press Enter for none.")
    expected_memory_contains = tuple(
        item.strip()
        for item in input("expected memory contains> ").split(",")
        if item.strip()
    )
    logical_answer = input("Complex logical task? [y/N]> ").strip().lower()
    return PromptScenario(
        question=question,
        expected_tools=expected_tools,
        response_keywords=response_keywords,
        expected_memory_contains=expected_memory_contains,
        logical=logical_answer == "y",
    )


def prompt_operator_for_memory_blocks() -> dict[str, str]:
    if not sys.stdin.isatty():
        raise RuntimeError("Creating a new simulated Letta agent requires a TTY operator to define memory blocks.")

    print("\n[new simulated Letta agent]")
    print("Define required memory blocks for the next agent.")
    memory_blocks = {}
    for label in ("human", "persona", "project", "tool_policy"):
        value = input(f"{label}> ").strip()
        if not value:
            raise RuntimeError(f"Memory block {label!r} is required.")
        memory_blocks[label] = value

    while True:
        label = input("extra memory block label, or Enter to finish> ").strip()
        if not label:
            break
        value = input(f"{label}> ").strip()
        if value:
            memory_blocks[label] = value
    return memory_blocks


def prompt_operator_for_extra_tools() -> dict[str, str]:
    if not sys.stdin.isatty():
        raise RuntimeError("Creating a simulated Letta agent requires a TTY operator to define extra tools.")

    print("\n[extra simulated tools]")
    print("Default Letta tools are always included. Add optional extra tools for this agent.")
    extra_tools = {}
    while True:
        name = input("extra tool name, or Enter to finish> ").strip()
        if not name:
            break
        if name in DEFAULT_SIMULATED_LETTA_TOOLS:
            raise ValueError(f"{name!r} is a default tool and is already included.")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Extra tool names must be valid function-style identifiers.")
        description = input(f"{name} description> ").strip()
        if not description:
            raise RuntimeError(f"Extra tool {name!r} requires a description.")
        extra_tools[name] = description
    return extra_tools


def prompt_operator_for_string_list(label: str) -> list[str]:
    if not sys.stdin.isatty():
        raise RuntimeError(f"Creating a simulated Letta agent requires a TTY operator to define {label}.")

    print(f"\n[{label}]")
    print("Enter one item per line. Submit an empty line to finish.")
    items = []
    while True:
        item = input(f"{label}> ").strip()
        if not item:
            break
        items.append(item)
    return items


def prompt_operator_for_mapping(key_label: str, value_label: str) -> dict[str, str]:
    if not sys.stdin.isatty():
        raise RuntimeError(f"Creating a simulated Letta agent requires a TTY operator to define {key_label} entries.")

    print(f"\n[{key_label} -> {value_label}]")
    print("Enter a key, then its value. Submit an empty key to finish.")
    mapping = {}
    while True:
        key = input(f"{key_label}> ").strip()
        if not key:
            break
        value = input(f"{value_label}> ").strip()
        if value:
            mapping[key] = value
    return mapping


def prompt_operator_for_default_tool_output() -> str:
    if not sys.stdin.isatty():
        raise RuntimeError("Creating a simulated Letta agent requires a TTY operator to define default tool output.")

    value = input("default tool output> ").strip()
    if not value:
        raise RuntimeError("Default tool output is required.")
    return value


class AgentToolCallReward:
    def __init__(
        self,
        letta_config: LettaRewardConfig,
        binary_config: BinaryRewardConfig,
        conversation_controller: InteractiveConversationController | None = None,
        environment: SimulatedLettaEnvironment | None = None,
    ) -> None:
        self.__name__ = "agent_tool_call_reward"
        self.letta_config = letta_config
        self.binary_config = binary_config
        self.conversation_controller = conversation_controller
        self.environment = environment or (conversation_controller.environment if conversation_controller else None)

    def __call__(
        self, prompts: list[Any], completions: list[Any], **_: Any
    ) -> list[float]:
        scores: list[float] = []
        first_rewarded_completion: tuple[str, RewardDecision] | None = None
        for prompt, completion in zip(prompts, completions, strict=True):
            completion_text = normalize_completion(completion)
            messages = as_messages(prompt)
            expected_tools = self.expected_tools_for_prompt(prompt)
            response_keywords = self.response_keywords_for_prompt(prompt)
            decision = self.judge_completion(
                messages=messages,
                completion_text=completion_text,
                expected_tools=expected_tools,
                response_keywords=response_keywords,
                expected_memory_contains=self.expected_memory_for_prompt(prompt),
            )
            scores.append(decision.reward)
            if decision.correct and first_rewarded_completion is None:
                first_rewarded_completion = (completion_text, decision)
        if self.conversation_controller:
            if first_rewarded_completion:
                completion_text, decision = first_rewarded_completion
                self.conversation_controller.apply_reward(completion_text, decision)
            else:
                self.conversation_controller.apply_punishment()
        return scores

    def expected_tools_for_prompt(self, prompt: Any) -> tuple[str, ...]:
        if self.conversation_controller:
            return self.conversation_controller.current_scenario.expected_tools
        return ()

    def response_keywords_for_prompt(self, prompt: Any) -> tuple[str, ...]:
        if self.conversation_controller:
            return self.conversation_controller.current_scenario.response_keywords
        return ()

    def expected_memory_for_prompt(self, prompt: Any) -> tuple[str, ...]:
        if self.conversation_controller:
            return self.conversation_controller.current_scenario.expected_memory_contains
        return ()

    def judge_completion(
        self,
        messages: list[dict[str, str]],
        completion_text: str,
        expected_tools: tuple[str, ...],
        response_keywords: tuple[str, ...],
        expected_memory_contains: tuple[str, ...],
    ) -> RewardDecision:
        tool_calls = extract_tool_calls(completion_text)
        called_tools = tuple(
            name for call in tool_calls if (name := tool_call_name(call))
        )
        expected_set = set(expected_tools)
        called_set = set(called_tools)

        if expected_set and not called_tools:
            return self.to_decision(False)
        if called_set != expected_set:
            return self.to_decision(False)
        if len(called_tools) != len(expected_tools):
            return self.to_decision(False)
        simulation = self.environment.clone() if self.environment else None
        tool_outputs = simulation.preview_tool_calls(tool_calls) if simulation else []
        if simulation and not simulation.memory_contains_all(expected_memory_contains):
            return self.to_decision(False)
        if not self.has_correct_response(completion_text, response_keywords):
            return self.to_decision(False)

        self.build_letta_request(messages)
        return self.to_decision(True, tool_outputs=tool_outputs, tool_calls=tool_calls)

    def has_correct_response(
        self, completion_text: str, response_keywords: tuple[str, ...]
    ) -> bool:
        response_text = strip_tool_call_markup(completion_text).lower()
        if not response_text:
            return False
        if response_keywords:
            return all(
                keyword.lower() in response_text for keyword in response_keywords
            )
        return True

    def build_letta_request(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        request: dict[str, Any] = {
            "messages": as_letta_message_create(messages),
            "streaming": False,
        }
        if self.letta_config.max_steps is not None:
            request["max_steps"] = self.letta_config.max_steps
        if self.letta_config.include_return_message_types:
            request["include_return_message_types"] = list(
                self.letta_config.include_return_message_types
            )
        return request

    def to_decision(
        self,
        is_correct: bool,
        tool_outputs: list[dict[str, Any]] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> RewardDecision:
        reward = (
            self.binary_config.reward if is_correct else self.binary_config.punishment
        )
        return RewardDecision(
            reward=reward,
            correct=is_correct,
            tool_outputs=tool_outputs,
            tool_calls=tool_calls,
        )


def build_letta_config(config: dict[str, Any]) -> LettaRewardConfig:
    letta = require_mapping(config, "letta")
    include_return_message_types = letta.get("include_return_message_types", ())
    if include_return_message_types is None:
        include_return_message_types = ()
    if not isinstance(include_return_message_types, list) or not all(
        isinstance(item, str) for item in include_return_message_types
    ):
        raise ValueError("letta.include_return_message_types must be a list of strings")

    return LettaRewardConfig(
        max_steps=int(letta["max_steps"])
        if letta.get("max_steps") is not None
        else None,
        include_return_message_types=tuple(include_return_message_types),
    )


def build_binary_config(config: dict[str, Any]) -> BinaryRewardConfig:
    binary = config.get("binary_reward", {})
    if not isinstance(binary, dict):
        raise ValueError("binary_reward must be a mapping when provided")
    reward = float(binary.get("reward", 1.0))
    punishment = float(binary.get("punishment", -1.0))
    if reward <= punishment:
        raise ValueError("binary_reward.reward must be greater than binary_reward.punishment")
    return BinaryRewardConfig(
        reward=reward,
        punishment=punishment,
    )


def build_interactive_config(config: dict[str, Any]) -> InteractiveConfig:
    raw_config = config.get("interactive", {})
    if not isinstance(raw_config, dict):
        raise ValueError("interactive must be a mapping when provided")
    max_rewarded_turns = int(raw_config.get("max_rewarded_turns", 11))
    if max_rewarded_turns <= 0:
        raise ValueError("interactive.max_rewarded_turns must be positive")
    return InteractiveConfig(
        enabled=bool(raw_config.get("enabled", True)),
        max_rewarded_turns=max_rewarded_turns,
        system_prompt=raw_config.get("system_prompt"),
    )


def build_reward(
    config: dict[str, Any],
    conversation_controller: InteractiveConversationController | None = None,
    environment: SimulatedLettaEnvironment | None = None,
) -> AgentToolCallReward:
    return AgentToolCallReward(
        build_letta_config(config),
        build_binary_config(config),
        conversation_controller=conversation_controller,
        environment=environment,
    )


def build_simulated_letta_environment(config: dict[str, Any]) -> SimulatedLettaEnvironment:
    raw_config = require_mapping(config, "simulated_letta")
    tool_response_mode = str(raw_config.get("tool_response_mode", "operator"))
    if tool_response_mode not in {"auto", "operator", "operator_with_default"}:
        raise ValueError("simulated_letta.tool_response_mode must be auto, operator, or operator_with_default")
    operator_tools = raw_config.get("operator_tools", ())
    if not isinstance(operator_tools, list) or not all(isinstance(item, str) for item in operator_tools):
        raise ValueError("simulated_letta.operator_tools must be a list of strings")
    unknown_operator_tools = set(operator_tools) - DEFAULT_SIMULATED_LETTA_TOOLS
    if unknown_operator_tools:
        raise ValueError(f"simulated_letta.operator_tools contains unknown tools: {sorted(unknown_operator_tools)}")
    return SimulatedLettaEnvironment(
        SimulatedLettaConfig(
            memory_blocks=prompt_operator_for_memory_blocks(),
            extra_tools=prompt_operator_for_extra_tools(),
            archival_memory=tuple(prompt_operator_for_string_list("initial archival memory")),
            files=prompt_operator_for_mapping("initial file path", "file contents"),
            web_results=prompt_operator_for_mapping("web search key", "web search result"),
            default_tool_output=prompt_operator_for_default_tool_output(),
            tool_response_mode=tool_response_mode,
            operator_tools=tuple(operator_tools),
        )
    )


def build_initial_live_task() -> list[PromptScenario]:
    return [prompt_operator_for_live_task()]


def build_interactive_stream_and_reward(config: dict[str, Any]):
    interactive_config = build_interactive_config(config)
    environment = build_simulated_letta_environment(config)
    controller = InteractiveConversationController(
        scenarios=build_initial_live_task(),
        interactive_config=interactive_config,
        environment=environment,
    )
    train_stream = LivePromptDataset(controller, require_mapping(config, "training"))
    reward = build_reward(config, conversation_controller=controller, environment=environment)
    return train_stream, reward


class LivePromptDataset:
    def __init__(
        self,
        controller: InteractiveConversationController,
        training_config: dict[str, Any],
    ) -> None:
        self.controller = controller
        self.length = max(1, int(training_config.get("max_steps", 1)))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _: int) -> dict[str, Any]:
        return {
            "prompt": self.controller.current_prompt(),
            "expected_tools": list(self.controller.current_scenario.expected_tools),
            "response_keywords": list(self.controller.current_scenario.response_keywords),
        }


def build_training_stream_and_reward(config: dict[str, Any]):
    interactive_config = build_interactive_config(config)
    if not interactive_config.enabled:
        raise ValueError(
            "This trainer is interactive only; set interactive.enabled: true"
        )
    return build_interactive_stream_and_reward(config)


def build_training_args(config: dict[str, Any]):
    import inspect

    from trl import GRPOConfig

    training = dict(require_mapping(config, "training"))
    supported_keys = set(inspect.signature(GRPOConfig.__init__).parameters)
    unsupported_keys = sorted(set(training) - supported_keys)
    for key in unsupported_keys:
        training.pop(key)
    if unsupported_keys:
        print(
            "Ignoring unsupported GRPOConfig training keys: "
            + ", ".join(unsupported_keys)
        )
    return GRPOConfig(**training)


def build_peft_config(config: dict[str, Any]):
    peft = config.get("peft")
    if not peft:
        return None
    if not isinstance(peft, dict):
        raise ValueError("peft must be a mapping when provided")

    from peft import LoraConfig

    if peft.get("type", "lora") != "lora":
        raise ValueError("Only peft.type: lora is supported")

    lora_kwargs = {key: value for key, value in peft.items() if key != "type"}
    return LoraConfig(**lora_kwargs)


def build_merge_config(config: dict[str, Any], adapter_output_dir: str) -> MergeConfig:
    raw_config = config.get("merge_lora", {})
    if raw_config is None:
        raw_config = {}
    if not isinstance(raw_config, dict):
        raise ValueError("merge_lora must be a mapping when provided")

    return MergeConfig(
        enabled=bool(raw_config.get("enabled", True)),
        output_dir=raw_config.get("output_dir") or f"{adapter_output_dir}-merged",
        dtype=str(raw_config.get("dtype", "auto")),
        safe_serialization=bool(raw_config.get("safe_serialization", True)),
    )


def resolve_torch_dtype(dtype: str):
    if dtype == "auto":
        return "auto"

    import torch

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(
            f"Unsupported merge_lora.dtype {dtype!r}; use auto, bf16, fp16, or fp32"
        )
    return dtype_map[dtype]


def merge_lora_adapter(
    model_name: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    tokenizer: Any,
    model_config: dict[str, Any],
    merge_config: MergeConfig,
) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=resolve_torch_dtype(merge_config.dtype),
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
    )
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(
        output_dir, safe_serialization=merge_config.safe_serialization
    )
    tokenizer.save_pretrained(output_dir)


def train_from_config(config_path: str | Path) -> None:
    from transformers import AutoTokenizer
    from trl import GRPOTrainer

    config = load_yaml(config_path)
    model_config = require_mapping(config, "model")
    model_name = str(model_config["name"])

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset, reward = build_training_stream_and_reward(config)
    trainer = GRPOTrainer(
        model=model_name,
        args=build_training_args(config),
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=reward,
        peft_config=build_peft_config(config),
    )
    trainer.train()

    output_dir = require_mapping(config, "training")["output_dir"]
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    merge_config = build_merge_config(config, str(output_dir))
    if merge_config.enabled:
        merge_lora_adapter(
            model_name=model_name,
            adapter_dir=output_dir,
            output_dir=merge_config.output_dir or f"{output_dir}-merged",
            tokenizer=tokenizer,
            model_config=model_config,
            merge_config=merge_config,
        )


def main() -> None:
    config_path = get_config_path()
    print(f"Starting GRPO tool-calling fine-tune from {config_path}")
    train_from_config(config_path)


if __name__ == "__main__":
    main()

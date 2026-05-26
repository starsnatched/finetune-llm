# finetune-llm

YAML-driven GRPO fine-tuning for improving `LiquidAI/LFM2.5-350M` tool-calling
behavior inside a real Letta agent environment.

There is no fixed training dataset. The coding-agent trainer generates live
tool-use prompts, judges the model's tool calls and response text, and applies a
binary reward.

In interactive mode, the trainer keeps a simulated Letta agent state with memory
blocks, archival memory, files, generated web search results, and tool returns.
A rewarded answer commits tool side effects and advances the conversation. A
punished answer resets to the same question and retries until the model earns a
reward. After 11 rewarded turns, the trainer generates a fresh question.
The trainer requires a TTY operator. Future Codex writes each natural user prompt
live and provides hidden expected-tool metadata. There are no prebuilt training
questions, templates, or fallback tasks.
After 11 rewards in a row, the trainer prompts the operator to define fresh
memory blocks for a new simulated Letta agent.
Initial memory blocks, archival memories, files, web results, and default tool
output are also defined live by the operator at startup.
Default simulated Letta tools are always included. When a new simulated agent is
created, the operator can add extra tools live; if the model invokes one, the
operator must provide the tool output live.

The default config is deliberately conservative: it trains a small LoRA adapter,
uses a low learning rate, and keeps a KL penalty active so tool-calling improves
without overwriting the model's general chat, instruction-following, multilingual,
and summarization behavior. After training, it saves both the LoRA adapter and a
merged standalone model checkpoint. The completion budget is set high enough for
long-form responses during rollouts.

## Files

- `main.py` - training entrypoint, with no `argparse`.
- `AGENTS.md` - interactive fine-tuning behavior contract.
- `configs/tool_calling_grpo.yaml` - example config.

## Install

```bash
uv sync
```

## Reward Contract

The trainer judges sampled completions locally. It punishes unnecessary, wrong,
or missing tool calls, and only rewards an exact correct tool call set plus a
usable response. Candidate tools execute against an isolated clone of the
simulated Letta environment; only rewarded candidates commit tool outputs and
memory changes to the live conversation.

For Letta parity, each sample is still represented with a Letta-shaped request:

```json
{
  "prompt": "user request text",
  "messages": [{"role": "user", "content": "user request text"}],
  "letta_request": {
    "messages": [{"role": "user", "content": "user request text"}],
    "streaming": false,
    "max_steps": 20
  },
  "completion": "candidate assistant output",
  "tool_calls": [{"name": "archival_memory_search", "arguments": {"query": "..."}}]
}
```

The simulated environment supports `memory`, `archival_memory_insert`,
`archival_memory_search`, `conversation_search`, `file_search`, `file_read`, and
`web_search`. For memory-specific behavior, the trainer uses the unified
`memory` tool, archival memory tools, and conversation search.

When `simulated_letta.tool_response_mode: operator`, tool calls prompt the
fine-tuning operator for a tool return. Press Enter to accept the simulator's
suggested output. Non-interactive shells use the generated output automatically.

## Run

Training was not run on this machine.

```bash
python main.py configs/tool_calling_grpo.yaml
```

or:

```bash
FINETUNE_CONFIG=configs/tool_calling_grpo.yaml python main.py
```

By default the adapter is saved to `training.output_dir`, and the merged model is
saved to `merge_lora.output_dir`.

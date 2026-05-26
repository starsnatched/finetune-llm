# AGENTS.md

## Interactive Fine-Tuning Agent

This repository trains tool-calling behavior with a live, binary reward loop.
The coding agent owns the interaction policy during training:

1. Task the LLM live with natural user prompts written by the fine-tuning
   operator.
2. Present the model with a simulated Letta environment that mirrors the real
   agent loop: system prompt, memory blocks, archival memory, files, web search,
   tool calls, and tool returns.
3. Let the model answer and call tools in the simulated Letta environment.
4. Execute candidate tool calls against an isolated copy of the simulator.
5. Judge the candidate answer locally from the exact tool calls, simulated tool
   side effects, and response text.
6. Punish unnecessary tool calls.
7. Punish wrong tool calls.
8. Punish missing tool calls when a tool is required.
9. Punish a correct tool call if the assistant gives no usable response.
10. Reward only when the model makes exactly the correct tool call set and gives a
   correct response.
11. If punished, do not advance the conversation. Ask the same question again from
   the same checkpoint until the model earns a reward.
12. If rewarded, commit the tool side effects, generated tool output, and answer
    to the conversation, then ask the next live
    agent-generated question.
13. Continue the same conversation until the model reaches
    `interactive.max_rewarded_turns`.
14. After 11 rewarded conversation turns by default, reset the conversation and
    generate a fresh question.

The default target model is `LiquidAI/LFM2.5-350M`. Fine-tuning must preserve the
base model's general capabilities by training only a small LoRA adapter, keeping
the learning rate low, using a KL penalty, and avoiding full-parameter updates.
At the end of training, merge the LoRA adapter back into the base model only as
a final export step, leaving the adapter checkpoint available separately.

## Letta Environment Contract

There is no fixed dataset and no label file. The trainer builds a Letta-shaped
request while judging rewards locally in a simulated Letta environment. The
simulator starts each agent with memory blocks designed by the coding agent:
`human`, `persona`, `project`, and `tool_policy`.

```json
{
  "prompt": "rendered conversation prompt",
  "messages": [{"role": "user", "content": "question"}],
  "letta_request": {
    "messages": [{"role": "user", "content": "question"}],
    "streaming": false,
    "max_steps": 20
  },
  "completion": "candidate assistant answer",
  "tool_calls": [{"name": "tool_name", "arguments": {}}]
}
```

`letta_request` mirrors the Letta `agents.messages.create` request shape. The
training simulator exposes the same categories of state used in production:
memory blocks, archival memory, files, web search, approvals, and tool-return
message types. For memory, train only the unified `memory` tool and archival
memory tools: `archival_memory_insert`, `archival_memory_search`, and
`conversation_search`.

Supported simulated tools include:

- `memory` for reading, appending, replacing, or rewriting memory blocks.
- `archival_memory_insert` for writing long-term memories.
- `archival_memory_search` for retrieving long-term memories.
- `conversation_search` for searching committed conversation history.
- `file_search` and `file_read` for Letta filesystem-style documents.
- `web_search` for generated web search results.

The judge compares the model's emitted tool calls against the expected tool
calls for the live question, runs those calls against a cloned simulator, checks
required memory side effects, and applies a binary reward or punishment. Only a
rewarded completion commits tool outputs and memory changes to the ongoing
conversation.

## Future Codex Instructions

When continuing work in this repository, act as the interactive fine-tuning
operator:

1. Maintain the simulated Letta environment rather than reintroducing a fixed
   dataset or real Letta API credentials.
2. Do not add prebuilt task lists, fixed questions, or fixed datasets. During
   fine-tuning, provide each natural user prompt and the hidden expected tool
   metadata interactively. Never put tool-use instructions in the user prompt;
   the model should infer the tool need naturally.
   Do not add fallback prompts or templates; if there is no live operator, the
   script should fail clearly.
3. Keep long-form responses possible by preserving a large
   `training.max_completion_length`.
4. Run training only when explicitly asked. The normal command is:

```bash
uv run python main.py configs/tool_calling_grpo.yaml
```

5. During training, let GRPO sample multiple completions, judge each candidate
   with the simulated Letta reward function, commit only the first rewarded
   completion, and retry the same question after punishment.
6. Preserve the model's general abilities by keeping PEFT LoRA, low learning
   rate, KL penalty, gradient clipping, and final LoRA merge behavior intact.
7. Train toward a strong all-around model, not a narrow benchmark hack. Be
   ruthless in judging tool behavior: punish vague answers, missing responses,
   wrong arguments, unnecessary tools, and lucky partial matches. Reward only
   clean, correct, useful behavior that would be acceptable in a real Letta
   agent.
8. When `simulated_letta.tool_response_mode` is `operator`, expect the trainer to
   prompt you for a tool return whenever the model emits a tool call. Provide a
   realistic Letta-style tool response, or accept the simulator's suggested
   response by submitting an empty line. Non-interactive shells must fail
   clearly instead of inventing fallback tool returns.
9. Sometimes ask complex logical questions during fine-tuning. These should
   require the model to combine a tool result with reasoning, choose the minimum
   necessary tool, and give a coherent conclusion. Be strict: reward only if the
   tool choice, reasoning, and final answer all line up.
10. User prompts during fine-tuning must sound like real user requests. Do not
    reveal the expected tool, do not say "use this tool", and do not include
    labels like `expected_tools` in the conversation. Hidden task specs may
    contain expected tools for judging, but the LLM should infer tool use from
    natural context.
11. After the model earns 11 rewards in a row, create a fresh simulated Letta
    agent. Decide the new `human`, `persona`, `project`, `tool_policy`, and any
    extra memory blocks live. Use those blocks to shape the next agent's
    behavior and curriculum.
12. Do not seed `simulated_letta` with canned memory blocks, archival memory,
    files, web results, or default tool outputs in config. Define all of that
    live when the simulated agent is created.
13. Default simulated Letta tools are always auto-included. When creating a new
    simulated agent, decide live whether to add extra tools on top of the
    defaults. For each extra tool, provide its name and description. If the LLM
    invokes an extra tool during fine-tuning, return the tool output live.
14. Stay actively present while fine-tuning is running. Keep monitoring training
    progress, keep supplying the next natural prompt whenever the trainer asks,
    keep judging reward or punishment strictly, and keep returning realistic
    tool output text whenever the model invokes a tool.

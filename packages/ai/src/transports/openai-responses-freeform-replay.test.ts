import type { AssistantMessage, AssistantMessageEvent, Context, Tool } from "@openclaw/llm-core";
import { describe, expect, it } from "vitest";
import { makeProviderModel } from "../providers/provider-model.test-support.js";
import { createAssistantOutput } from "./assistant-output.js";
import {
  defineResponsesFreeformToolParameters,
  resolveResponsesFreeformTools,
} from "./openai-responses-freeform-tools.js";
import { buildOpenAIResponsesParams } from "./openai-responses-params-internal.js";
import { processResponsesStream } from "./openai-responses-stream-internal.js";

const model = makeProviderModel("openai-responses", "openai", "gpt-5.6-luna", {
  baseUrl: "https://api.openai.com/v1",
});
const proxy = { ...model, baseUrl: "https://proxy.example/v1" };
const execTool: Tool = {
  name: "exec",
  description: "Run JavaScript.",
  parameters: defineResponsesFreeformToolParameters(
    {
      type: "object",
      properties: { code: { type: "string" }, title: { type: "string" } },
      required: ["code"],
    } as never,
    { pragma: "// @exec:", sourceField: "code" },
  ),
};
const withItemIds = { replayResponsesItemIds: true };
const input = '// @exec: {"title":"List files"}\nreturn await ls({ path: "." });';
const reasoning = {
  type: "thinking",
  thinking: "",
  thinkingSignature: JSON.stringify({ type: "reasoning", id: "rs_1", summary: [] }),
} as const;

async function streamCustomCall(callInput = input) {
  const output = createAssistantOutput(model);
  const events: AssistantMessageEvent[] = [];
  const item = {
    type: "custom_tool_call",
    id: "ctc_abc",
    call_id: "call_abc",
    name: "exec",
    input: callInput,
    status: "completed",
  };
  const wire = [
    { type: "response.created", sequence_number: 0, response: { id: "resp_1", output: [] } },
    {
      type: "response.output_item.added",
      output_index: 0,
      sequence_number: 1,
      item: { ...item, input: "", status: "in_progress" },
    },
    ...[callInput.slice(0, 20), callInput.slice(20, 40), callInput.slice(40)].map(
      (delta, index) => ({
        type: "response.custom_tool_call_input.delta",
        item_id: "ctc_abc",
        output_index: 0,
        sequence_number: index + 2,
        delta,
      }),
    ),
    {
      type: "response.custom_tool_call_input.done",
      item_id: "ctc_abc",
      output_index: 0,
      sequence_number: 5,
      input: callInput,
    },
    { type: "response.output_item.done", output_index: 0, sequence_number: 6, item },
    {
      type: "response.completed",
      sequence_number: 7,
      response: { id: "resp_1", status: "completed", output: [item] },
    },
  ];
  async function* source() {
    yield* wire;
  }
  await processResponsesStream(source(), output, { push: (event) => events.push(event) }, model, {
    freeformTools: resolveResponsesFreeformTools(model, [execTool]),
  });
  return { output, events };
}

function history(assistant: AssistantMessage, reasoned = false): Context {
  const call = assistant.content.find((block) => block.type === "toolCall");
  if (call?.type !== "toolCall") {
    throw new Error("missing tool call");
  }
  return {
    tools: [execTool],
    messages: [
      { role: "user", content: "list files", timestamp: 1 },
      reasoned ? { ...assistant, content: [reasoning, ...assistant.content] } : assistant,
      {
        role: "toolResult",
        toolCallId: call.id,
        toolName: "exec",
        content: [{ type: "text", text: "a.txt" }],
        isError: false,
        timestamp: 3,
      },
    ],
  };
}

describe("freeform exec on native Responses", () => {
  it("streams a custom call into the same exec toolCall block with previews", async () => {
    const { output, events } = await streamCustomCall();
    expect(output.stopReason).toBe("toolUse");
    expect(output.content).toEqual([
      expect.objectContaining({
        type: "toolCall",
        name: "exec",
        arguments: { title: "List files", code: 'return await ls({ path: "." });' },
        argumentsSignature: {
          value: JSON.stringify({ title: "List files", code: 'return await ls({ path: "." });' }),
          raw: input,
        },
      }),
    ]);
    const deltas = events.filter((event) => event.type === "toolcall_delta");
    expect(deltas.length).toBeGreaterThan(0);
    expect(events.at(-1)?.type).not.toBe("error");
  });

  it("projects the custom tool and replays custom call + output byte-identically", async () => {
    const { output } = await streamCustomCall();
    const params = buildOpenAIResponsesParams(model, history(output, true), withItemIds);
    expect(params.tools).toEqual([
      expect.objectContaining({ type: "custom", name: "exec", format: expect.any(Object) }),
    ]);
    const items = params.input.filter(
      (item) => "type" in item && item.type !== "message" && item.type !== "reasoning",
    );
    expect(items).toEqual([
      { type: "custom_tool_call", id: "ctc_abc", call_id: "call_abc", name: "exec", input },
      { type: "custom_tool_call_output", call_id: "call_abc", output: "a.txt" },
    ]);
  });

  it("falls back to function tools and function replay off the native route", async () => {
    const { output } = await streamCustomCall();
    const params = buildOpenAIResponsesParams(proxy, history(output), undefined);
    expect(params.tools).toEqual([expect.objectContaining({ type: "function", name: "exec" })]);
    const call = params.input.find((item) => "type" in item && item.type === "function_call");
    expect(call).toEqual(
      expect.objectContaining({
        type: "function_call",
        name: "exec",
        arguments: JSON.stringify({
          title: "List files",
          code: 'return await ls({ path: "." });',
        }),
      }),
    );
    expect(call).not.toHaveProperty("id");
    expect(
      params.input.some((item) => "type" in item && item.type === "function_call_output"),
    ).toBe(true);
  });

  it("drops the item id when edited arguments no longer match the saved input", async () => {
    const { output } = await streamCustomCall();
    const call = output.content[0];
    if (call?.type !== "toolCall") {
      throw new Error("missing tool call");
    }
    call.arguments = { ...call.arguments, code: "return 1;" };
    const params = buildOpenAIResponsesParams(model, history(output, true), withItemIds);
    const replayed = params.input.find(
      (item) => "type" in item && item.type === "custom_tool_call",
    );
    expect(replayed).toEqual({
      type: "custom_tool_call",
      call_id: "call_abc",
      name: "exec",
      input: '// @exec: {"title":"List files"}\nreturn 1;',
    });
  });

  it("replays function-shaped history from before the switch as custom calls", () => {
    const assistant = {
      ...createAssistantOutput(model),
      stopReason: "toolUse",
      content: [
        {
          type: "toolCall",
          id: "call_old|fc_old",
          name: "exec",
          arguments: { code: "return 2;" },
        },
      ],
    } as AssistantMessage;
    const params = buildOpenAIResponsesParams(model, history(assistant), undefined);
    const replayed = params.input.find(
      (item) => "type" in item && item.type === "custom_tool_call",
    );
    expect(replayed).toEqual({
      type: "custom_tool_call",
      call_id: "call_old",
      name: "exec",
      input: "return 2;",
    });
  });

  it("never replays JSON-shaped source as function arguments after a route switch", async () => {
    const { output } = await streamCustomCall("{}");
    const params = buildOpenAIResponsesParams(proxy, history(output, true), withItemIds);
    const call = params.input.find((item) => "type" in item && item.type === "function_call");
    expect(call).toEqual({
      type: "function_call",
      call_id: "call_abc",
      name: "exec",
      arguments: JSON.stringify({ code: "{}" }),
    });
  });

  it.each([
    [model, { type: "custom", name: "exec" }],
    [proxy, { type: "function", name: "exec" }],
  ] as const)("projects a forced exec choice onto the declared tool type", (target, expected) => {
    const context: Context = {
      tools: [execTool],
      messages: [{ role: "user", content: "x", timestamp: 1 }],
    };
    const forced = buildOpenAIResponsesParams(target, context, {
      toolChoice: { type: "function", name: "exec" },
    });
    expect(forced.tool_choice).toEqual(expected);
    const allowed = buildOpenAIResponsesParams(target, context, {
      toolChoice: {
        type: "allowed_tools",
        mode: "required",
        tools: [{ type: "function", name: "exec" }],
      },
    });
    expect(allowed.tool_choice).toEqual({
      type: "allowed_tools",
      mode: "required",
      tools: [expected],
    });
  });

  it("pairs a tool result with its call's wire type even under an unknown tool name", async () => {
    const { output } = await streamCustomCall();
    const context = history(output);
    const result = context.messages[2];
    if (result?.role !== "toolResult") {
      throw new Error("missing tool result");
    }
    context.messages[2] = { ...result, toolName: "unknown" };
    const params = buildOpenAIResponsesParams(model, context, undefined);
    expect(params.input.filter((item) => "call_id" in item).map((item) => item.type)).toEqual([
      "custom_tool_call",
      "custom_tool_call_output",
    ]);
  });

  it("rebuilds oversized saved input from bounded arguments", () => {
    const raw = `// @exec: ${" ".repeat(1_100_000)}{}\nreturn 1;`;
    const assistant = {
      ...createAssistantOutput(model),
      stopReason: "toolUse",
      content: [
        {
          type: "toolCall",
          id: "call_big|ctc_big",
          name: "exec",
          arguments: { code: "return 1;" },
          argumentsSignature: { value: JSON.stringify({ code: "return 1;" }), raw },
        },
      ],
    } as AssistantMessage;
    const params = buildOpenAIResponsesParams(model, history(assistant, true), withItemIds);
    expect(params.input.find((item) => "type" in item && item.type === "custom_tool_call")).toEqual(
      {
        type: "custom_tool_call",
        call_id: "call_big",
        name: "exec",
        input: "return 1;",
      },
    );
  });

  it("drops a custom item id when an edited call replays as a function", async () => {
    const { output } = await streamCustomCall();
    const call = output.content[0];
    if (call?.type !== "toolCall") {
      throw new Error("missing tool call");
    }
    call.arguments = { ...call.arguments, code: "return 1;" };
    const params = buildOpenAIResponsesParams(proxy, history(output, true), withItemIds);
    const replayed = params.input.find((item) => "type" in item && item.type === "function_call");
    expect(replayed).not.toHaveProperty("id");
  });

  it.each([
    ["custom then function", true, "custom_tool_call", "function_call"],
    ["function then custom", true, "function_call", "custom_tool_call"],
    ["custom then function, terminal only", false, "custom_tool_call", "function_call"],
    ["function then custom, terminal only", false, "function_call", "custom_tool_call"],
  ] as const)(
    "rejects a call that changes wire kind (%s)",
    async (_name, streamed, first, second) => {
      const call = (type: string) =>
        type === "custom_tool_call"
          ? { type, id: "ctc_1", call_id: "call_1", name: "exec", input: "return 1;" }
          : {
              type,
              id: "fc_1",
              call_id: "call_1",
              name: "exec",
              arguments: '{"code":"return 1;"}',
            };
      const wire = [
        {
          type: "response.output_item.added",
          output_index: 0,
          item: { ...call(first), status: "in_progress" },
        },
        ...(streamed
          ? [{ type: "response.output_item.done", output_index: 0, item: call(second) }]
          : []),
        {
          type: "response.completed",
          response: { id: "resp_1", status: "completed", output: [call(second)] },
        },
      ];
      async function* source() {
        yield* wire;
      }
      const run = processResponsesStream(
        source() as never,
        createAssistantOutput(model),
        { push() {} },
        model,
        {
          freeformTools: resolveResponsesFreeformTools(model, [execTool]),
        },
      );
      await expect(run).rejects.toThrow("Responses stream changed output item identity");
    },
  );
});

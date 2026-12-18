import { expect, it, onTestFinished } from "vitest";
import { resolveResponsesFreeformTools } from "../../packages/ai/src/transports/openai-responses-freeform-tools.js";
import { toToolDefinitions } from "./agent-tool-definition-adapter.js";
import { createCodeModeTools } from "./code-mode.js";
import { normalizeOpenAIResponsesToolCallIds } from "./embedded-agent-helpers/openai.js";
import { createAgentHarnessToolSurfaceRuntimeCore } from "./harness/tool-surface-bridge.js";
import { fakeTool } from "./test-helpers/fake-tool.js";
import { createToolSearchCatalogRef } from "./tool-search-catalog.js";

const native = {
  provider: "openai",
  api: "openai-responses",
  baseUrl: "https://api.openai.com/v1",
};

it.each([false, true])("marks exec as freeform only when requested (%s)", (freeformExec) => {
  const config = { tools: { codeMode: true } };
  const [exec, wait] = createCodeModeTools({
    config,
    runtimeConfig: config,
    catalogRef: createToolSearchCatalogRef(),
    freeformExec,
  });
  const formats = resolveResponsesFreeformTools(native as never, [exec!, wait!] as never);
  expect(formats ? [...formats.keys()] : []).toEqual(freeformExec ? ["exec"] : []);
  expect(exec!.description.includes("Input is raw JavaScript source")).toBe(freeformExec);
  expect(exec!.description.includes("`code` is JavaScript")).toBe(!freeformExec);
});

it.each([
  [true, ["exec"]],
  [false, []],
] as const)(
  "carries the freeform exec mark through the tool surface to definitions (%s)",
  (freeformExec, expected) => {
    const config = { agents: { entries: { main: {} } }, tools: { codeMode: true } };
    const runtime = createAgentHarnessToolSurfaceRuntimeCore({
      config,
      agentId: "main",
      sessionKey: "agent:main:dashboard:freeform",
      modelToolsEnabled: true,
      model: { ...native, contextWindow: 200_000 },
      freeformExec,
    });
    onTestFinished(runtime.cleanup);
    const tools = runtime.compactTools([fakeTool("read", "Read a file.")], {
      localModelLeanApplied: true,
    }).tools;
    const formats = resolveResponsesFreeformTools(
      native as never,
      toToolDefinitions(tools) as never,
    );
    expect(formats ? [...formats.keys()] : []).toEqual(expected);
  },
);

it("keeps custom tool call item ids through runner replay normalization", () => {
  const messages = [
    {
      role: "assistant",
      content: [{ type: "toolCall", id: "call_abc|ctc_abc", name: "exec", arguments: {} }],
    },
    {
      role: "toolResult",
      toolCallId: "call_abc|ctc_abc",
      toolName: "exec",
      content: [],
      isError: false,
      timestamp: 2,
    },
  ] as never;
  expect(normalizeOpenAIResponsesToolCallIds(messages)).toBe(messages);
});

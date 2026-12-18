import { describe, expect, it } from "vitest";
import {
  createResponsesFreeformStreamProjector,
  defineResponsesFreeformToolParameters,
  formatResponsesFreeformInput,
  parseResponsesFreeformInput,
  projectResponsesFreeformTool,
  resolveResponsesFreeformTools,
  supportsResponsesFreeformTools,
} from "./openai-responses-freeform-tools.js";
import type { OpenAIResponsesStreamEvent } from "./openai-responses-stream-types-internal.js";

const format = { pragma: "// @exec:", sourceField: "code" };
const native = {
  provider: "openai",
  api: "openai-responses",
  baseUrl: "https://api.openai.com/v1",
};

describe("freeform input", () => {
  it.each([
    ["plain source", "return 1;", { code: "return 1;" }],
    [
      "pragma",
      '// @exec: {"title":"Read files","awaitResults":true}\nconst a = `x\n`;\nreturn a;',
      { title: "Read files", awaitResults: true, code: "const a = `x\n`;\nreturn a;" },
    ],
    [
      "indented pragma with CRLF",
      '  // @exec: {"title":"t"}\r\nreturn 2;',
      { title: "t", code: "return 2;" },
    ],
    [
      "invalid pragma stays source",
      "// @exec: {nope\nreturn 3;",
      { code: "// @exec: {nope\nreturn 3;" },
    ],
    [
      "pragma without newline stays source",
      '// @exec: {"title":"t"}',
      { code: '// @exec: {"title":"t"}' },
    ],
    ["pragma cannot override code", '// @exec: {"code":"x"}\nreturn 4;', { code: "return 4;" }],
  ])("parses %s", (_, input, expected) => {
    expect(parseResponsesFreeformInput(input, format)).toEqual(expected);
  });

  it.each([
    { code: "return 1;" },
    { title: "Read files", awaitResults: true, code: "return `a\nb`;" },
    { code: '// @exec: {"title":"t"}\nreturn 1;' },
  ])("round-trips %j", (args) => {
    expect(parseResponsesFreeformInput(formatResponsesFreeformInput(args, format), format)).toEqual(
      args,
    );
  });
});

describe("freeform tool surface", () => {
  it("emits Codex's exec grammar", () => {
    expect(projectResponsesFreeformTool("exec", "Run JavaScript.", format)).toEqual({
      type: "custom",
      name: "exec",
      description: "Run JavaScript.",
      format: {
        type: "grammar",
        syntax: "lark",
        definition: String.raw`
start: pragma_source | plain_source
pragma_source: PRAGMA_LINE NEWLINE SOURCE
plain_source: SOURCE

PRAGMA_LINE: /[ \t]*\/\/ @exec:[^\r\n]*/
NEWLINE: /\r?\n/
SOURCE: /[\s\S]+/
`,
      },
    });
  });

  it("engages only for marked parameters on the native Responses endpoint", () => {
    const marked = defineResponsesFreeformToolParameters(
      { type: "object", properties: {} },
      format,
    );
    const tools = [
      { name: "exec", description: "", parameters: marked },
      { name: "read", description: "", parameters: { type: "object", properties: {} } },
    ] as never;
    expect([...(resolveResponsesFreeformTools(native, tools) ?? [])]).toEqual([["exec", format]]);
    for (const model of [
      { ...native, baseUrl: "https://proxy.example/v1" },
      { ...native, provider: "azure-openai" },
      { ...native, api: "openai-completions" },
      { ...native, baseUrl: "" },
    ]) {
      expect(resolveResponsesFreeformTools(model as never, tools)).toBeUndefined();
    }
    expect(supportsResponsesFreeformTools({ contextWindow: 1 })).toBe(false);
    expect(supportsResponsesFreeformTools(undefined)).toBe(false);
  });
});

describe("freeform stream projection", () => {
  const item = (input: string, status = "completed") => ({
    type: "custom_tool_call",
    id: "ctc_1",
    call_id: "call_1",
    name: "exec",
    input,
    status,
  });
  const run = (deltas: string[]) => {
    const project = createResponsesFreeformStreamProjector(new Map([["exec", format]]));
    const input = deltas.join("");
    const events = [
      {
        type: "response.output_item.added",
        output_index: 0,
        sequence_number: 1,
        item: item("", "in_progress"),
      },
      ...deltas.map((delta, index) => ({
        type: "response.custom_tool_call_input.delta",
        item_id: "ctc_1",
        output_index: 0,
        sequence_number: index + 2,
        delta,
      })),
      {
        type: "response.custom_tool_call_input.done",
        item_id: "ctc_1",
        output_index: 0,
        sequence_number: 90,
        input,
      },
      {
        type: "response.output_item.done",
        output_index: 0,
        sequence_number: 91,
        item: item(input),
      },
    ] as unknown as OpenAIResponsesStreamEvent[];
    return events.map(project);
  };
  const streamedJson = (projected: ReturnType<typeof run>) =>
    projected
      .flatMap((event) =>
        event?.type === "response.function_call_arguments.delta" ? [event.delta] : [],
      )
      .join("");

  it.each([
    [["return ", "1;"]],
    [["// @ex", 'ec: {"title":"T"}', '\nconst s = "q";\n', "return s;"]],
    [["// not a pragma\n", "return 2;"]],
    [["text('\uD83D", "\uDE00');"]],
  ])("streams an exact JSON prefix of the final arguments (%j)", (deltas) => {
    const projected = run(deltas);
    const input = deltas.join("");
    const final = JSON.stringify(parseResponsesFreeformInput(input, format));
    const streamed = streamedJson(projected);
    expect(final.startsWith(streamed)).toBe(true);
    expect(streamed).not.toMatch(/\\ud83d$/i);
    expect(projected.at(-2)).toMatchObject({
      type: "response.function_call_arguments.done",
      arguments: final,
    });
    expect(projected.at(-1)).toMatchObject({
      type: "response.output_item.done",
      item: { type: "function_call", id: "ctc_1", call_id: "call_1", arguments: final, input },
    });
  });

  it("holds pragma deltas until the first line is complete", () => {
    const projected = run(["// @exec:", ' {"title":"T"}', "\nreturn 1;"]);
    expect(projected.slice(1, 3)).toEqual([undefined, undefined]);
    expect(projected[3]).toMatchObject({ delta: '{"title":"T","code":"return 1;' });
  });

  it("leaves other custom tools and function calls untouched", () => {
    const project = createResponsesFreeformStreamProjector(new Map([["exec", format]]));
    const other = {
      type: "response.output_item.done",
      output_index: 0,
      item: { ...item("x"), name: "apply_patch" },
    } as unknown as OpenAIResponsesStreamEvent;
    expect(project(other)).toBe(other);
  });
});

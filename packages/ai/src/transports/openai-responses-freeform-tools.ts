import { isRecord } from "@openclaw/normalization-core/record-coerce";
import type {
  CustomTool,
  ResponseCreateParamsStreaming,
  ResponseCustomToolCall,
  ResponseFunctionToolCall,
} from "openai/resources/responses/responses.js";
import type { Model, Tool } from "../types.js";
import { parseJsonObjectPreservingUnsafeIntegers } from "./json-unsafe-integers.js";
import { supportsNativeOpenAIResponsesEndpoint } from "./openai-responses-endpoint.js";
import type { OpenAIResponsesStreamEvent } from "./openai-responses-stream-types-internal.js";

export type ResponsesFreeformToolFormat = {
  readonly pragma: string;
  readonly sourceField: string;
};

export type ResponsesFreeformTools = ReadonlyMap<string, ResponsesFreeformToolFormat>;

const freeformParameters = new WeakMap<object, ResponsesFreeformToolFormat>();

export function defineResponsesFreeformToolParameters<T extends object>(
  parameters: T,
  format: ResponsesFreeformToolFormat,
): T {
  freeformParameters.set(parameters, format);
  return parameters;
}

export function readResponsesFreeformToolFormat(
  parameters: unknown,
): ResponsesFreeformToolFormat | undefined {
  return isRecord(parameters) ? freeformParameters.get(parameters) : undefined;
}

export function supportsResponsesFreeformTools(model: unknown): boolean {
  return (
    isRecord(model) &&
    typeof model.provider === "string" &&
    typeof model.api === "string" &&
    (model.baseUrl === undefined || typeof model.baseUrl === "string") &&
    supportsNativeOpenAIResponsesEndpoint({
      provider: model.provider,
      api: model.api,
      baseUrl: model.baseUrl,
    })
  );
}

export function resolveResponsesFreeformTools(
  model: Pick<Model, "provider" | "api" | "baseUrl">,
  tools: readonly Tool[] | undefined,
): ResponsesFreeformTools | undefined {
  if (!tools?.length || !supportsResponsesFreeformTools(model)) {
    return undefined;
  }
  const formats = new Map<string, ResponsesFreeformToolFormat>();
  for (const tool of tools) {
    const format = readResponsesFreeformToolFormat(tool.parameters);
    if (format) {
      formats.set(tool.name, format);
    }
  }
  return formats.size > 0 ? formats : undefined;
}

function escapeLarkRegex(text: string): string {
  return text.replace(/[\\/.*+?^${}()|[\]-]/g, "\\$&");
}

export function projectResponsesFreeformTool(
  name: string,
  description: string | null | undefined,
  format: ResponsesFreeformToolFormat,
): CustomTool {
  return {
    type: "custom",
    name,
    ...(description ? { description } : {}),
    format: {
      type: "grammar",
      syntax: "lark",
      definition: [
        "",
        "start: pragma_source | plain_source",
        "pragma_source: PRAGMA_LINE NEWLINE SOURCE",
        "plain_source: SOURCE",
        "",
        `PRAGMA_LINE: /[ \\t]*${escapeLarkRegex(format.pragma)}[^\\r\\n]*/`,
        "NEWLINE: /\\r?\\n/",
        "SOURCE: /[\\s\\S]+/",
        "",
      ].join("\n"),
    },
  };
}

type ResponsesToolChoice = NonNullable<ResponseCreateParamsStreaming["tool_choice"]>;

export function projectResponsesFreeformToolChoice(
  choice: ResponsesToolChoice,
  tools: ResponsesFreeformTools | undefined,
): ResponsesToolChoice {
  if (!tools || typeof choice !== "object") {
    return choice;
  }
  if (choice.type === "function") {
    return tools.has(choice.name) ? { type: "custom", name: choice.name } : choice;
  }
  if (choice.type !== "allowed_tools") {
    return choice;
  }
  return {
    ...choice,
    tools: choice.tools.map((tool) =>
      tool.type === "function" && typeof tool.name === "string" && tools.has(tool.name)
        ? { type: "custom", name: tool.name }
        : tool,
    ),
  };
}

function readPragmaFields(
  line: string,
  format: ResponsesFreeformToolFormat,
): Record<string, unknown> | undefined {
  const text = line.replace(/\r$/, "").replace(/^[ \t]*/, "");
  const fields = text.startsWith(format.pragma)
    ? parseJsonObjectPreservingUnsafeIntegers(text.slice(format.pragma.length))
    : undefined;
  if (!fields) {
    return undefined;
  }
  const { [format.sourceField]: _source, ...options } = fields;
  return options;
}

export function parseResponsesFreeformInput(
  input: string,
  format: ResponsesFreeformToolFormat,
): Record<string, unknown> {
  const newline = input.indexOf("\n");
  const fields = newline === -1 ? undefined : readPragmaFields(input.slice(0, newline), format);
  return fields
    ? { ...fields, [format.sourceField]: input.slice(newline + 1) }
    : { [format.sourceField]: input };
}

export function formatResponsesFreeformInput(
  args: Record<string, unknown>,
  format: ResponsesFreeformToolFormat,
): string {
  const { [format.sourceField]: source, ...fields } = args;
  const code = typeof source === "string" ? source : "";
  const newline = code.indexOf("\n");
  const needsPragma =
    Object.keys(fields).length > 0 ||
    (newline !== -1 && readPragmaFields(code.slice(0, newline), format) !== undefined);
  return needsPragma ? `${format.pragma} ${JSON.stringify(fields)}\n${code}` : code;
}

type FunctionCallWithInput = ResponseFunctionToolCall & { input: string };

function toFunctionCall(
  item: ResponseCustomToolCall,
  format: ResponsesFreeformToolFormat,
  started = false,
): FunctionCallWithInput {
  const { type: _type, input, ...rest } = item;
  return {
    ...rest,
    type: "function_call",
    arguments: started ? "" : JSON.stringify(parseResponsesFreeformInput(input, format)),
    input,
  };
}

export function readResponsesFreeformInput(item: unknown): string | undefined {
  return isRecord(item) && typeof item.input === "string" ? item.input : undefined;
}

type StreamState = {
  format: ResponsesFreeformToolFormat;
  raw: string;
  header?: string;
  held: string;
};

function isHighSurrogate(code: number): boolean {
  return code >= 0xd800 && code <= 0xdbff;
}

function escapeJsonChunk(text: string): string {
  return JSON.stringify(text).slice(1, -1);
}

export function createResponsesFreeformStreamProjector(tools: ResponsesFreeformTools) {
  const states = new Map<string, StreamState>();
  const keys = (event: { item_id?: unknown; output_index?: unknown; item?: unknown }) => {
    const itemId =
      typeof event.item_id === "string"
        ? event.item_id
        : isRecord(event.item) && typeof event.item.id === "string"
          ? event.item.id
          : undefined;
    return [
      itemId && `id:${itemId}`,
      typeof event.output_index === "number" && `index:${event.output_index}`,
    ].filter((key): key is string => typeof key === "string");
  };
  const resolve = (event: Parameters<typeof keys>[0]) => {
    for (const key of keys(event)) {
      const state = states.get(key);
      if (state) {
        return state;
      }
    }
    return undefined;
  };
  const headerFor = (state: StreamState): string | undefined => {
    const newline = state.raw.indexOf("\n");
    const firstLine = newline === -1 ? state.raw : state.raw.slice(0, newline);
    const lead = firstLine.replace(/^[ \t]*/, "");
    const couldBePragma =
      lead.length < state.format.pragma.length
        ? state.format.pragma.startsWith(lead)
        : lead.startsWith(state.format.pragma);
    if (couldBePragma && newline === -1) {
      return undefined;
    }
    const fields = couldBePragma ? readPragmaFields(firstLine, state.format) : undefined;
    state.held = fields ? state.raw.slice(newline + 1) : state.raw;
    const prefix = JSON.stringify(fields ?? {}).slice(0, -1);
    return `${prefix}${prefix.length > 1 ? "," : ""}${JSON.stringify(state.format.sourceField)}:"`;
  };
  const takeDelta = (state: StreamState, delta: string): string => {
    state.raw += delta;
    let pending: string;
    let emitted = "";
    if (state.header === undefined) {
      state.header = headerFor(state);
      if (state.header === undefined) {
        return "";
      }
      emitted = state.header;
      pending = state.held;
    } else {
      pending = state.held + delta;
    }
    const keep = pending.length > 0 && isHighSurrogate(pending.charCodeAt(pending.length - 1));
    state.held = keep ? pending.slice(-1) : "";
    return emitted + escapeJsonChunk(keep ? pending.slice(0, -1) : pending);
  };

  return (event: OpenAIResponsesStreamEvent): OpenAIResponsesStreamEvent | undefined => {
    if (
      (event.type === "response.output_item.added" || event.type === "response.output_item.done") &&
      event.item.type === "custom_tool_call"
    ) {
      const format = tools.get(event.item.name);
      if (!format) {
        return event;
      }
      const started = event.type === "response.output_item.added";
      if (started) {
        const state: StreamState = { format, raw: "", held: "" };
        for (const key of keys(event)) {
          states.set(key, state);
        }
      }
      return { ...event, item: toFunctionCall(event.item, format, started) };
    }
    if (event.type === "response.custom_tool_call_input.delta") {
      const state = resolve(event);
      if (!state) {
        return event;
      }
      const delta = takeDelta(state, event.delta);
      return delta
        ? {
            type: "response.function_call_arguments.delta",
            item_id: event.item_id,
            output_index: event.output_index,
            sequence_number: event.sequence_number,
            delta,
          }
        : undefined;
    }
    if (event.type === "response.custom_tool_call_input.done") {
      const state = resolve(event);
      if (!state) {
        return event;
      }
      return {
        type: "response.function_call_arguments.done",
        item_id: event.item_id,
        output_index: event.output_index,
        sequence_number: event.sequence_number,
        arguments: JSON.stringify(parseResponsesFreeformInput(event.input, state.format)),
      };
    }
    if (
      (event.type === "response.completed" ||
        event.type === "response.incomplete" ||
        event.type === "response.failed") &&
      event.response.output?.some((item) => item.type === "custom_tool_call")
    ) {
      return {
        ...event,
        response: {
          ...event.response,
          output: event.response.output.map((item) => {
            const format = item.type === "custom_tool_call" ? tools.get(item.name) : undefined;
            return format && item.type === "custom_tool_call" ? toFunctionCall(item, format) : item;
          }),
        },
      };
    }
    return event;
  };
}

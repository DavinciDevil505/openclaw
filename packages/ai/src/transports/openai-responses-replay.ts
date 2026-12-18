import { isRecord } from "@openclaw/normalization-core/record-coerce";
import {
  boundSerializedToolArgumentsForReplay,
  boundToolCallArgumentsForReplay,
} from "../tool-arguments-replay.js";
import type { Api, ToolCall } from "../types.js";
import { parseJsonObjectPreservingUnsafeIntegers } from "./json-unsafe-integers.js";
import type { ReplayableResponseReasoningItem } from "./openai-responses-contracts.js";
import {
  formatResponsesFreeformInput,
  parseResponsesFreeformInput,
  type ResponsesFreeformToolFormat,
} from "./openai-responses-freeform-tools.js";

export function normalizeOpenAIResponsesReasoningReplayItem(
  item: ReplayableResponseReasoningItem,
  api: Api,
): ReplayableResponseReasoningItem {
  if (api === "openai-chatgpt-responses") {
    return Array.isArray(item.summary) ? item : { ...item, summary: [] };
  }
  return {
    id: item.id,
    type: "reasoning",
    summary: [],
    ...(Array.isArray(item.content) && item.content.length === 0 ? { content: [] } : {}),
    status: item.status,
    encrypted_content: item.encrypted_content,
  };
}

export function replayOpenAIResponsesToolArguments(
  block: ToolCall,
  providerStyle: boolean,
  sameModel: boolean,
): { value: string; rewritten: boolean } {
  const value = providerStyle
    ? JSON.stringify(block.arguments)
    : typeof block.arguments === "string"
      ? block.arguments
      : JSON.stringify(block.arguments ?? {});
  const signature = block.argumentsSignature;
  const savedRaw =
    signature && signature.value === value && typeof signature.raw === "string"
      ? signature.raw
      : undefined;
  const savedJson =
    savedRaw !== undefined &&
    JSON.stringify(parseJsonObjectPreservingUnsafeIntegers(savedRaw)) === value;
  const replay = sameModel && savedJson && savedRaw !== undefined ? savedRaw : value;
  const bounded = boundSerializedToolArgumentsForReplay(replay);
  return {
    value: bounded,
    rewritten: bounded !== replay || (savedRaw !== undefined && !savedJson),
  };
}

export function replayOpenAIResponsesFreeformInput(
  block: ToolCall,
  format: ResponsesFreeformToolFormat,
  sameModel: boolean,
): { value: string; rewritten: boolean } {
  const bounded = boundToolCallArgumentsForReplay(block);
  const args = isRecord(bounded.arguments) ? bounded.arguments : {};
  const signature = bounded.argumentsSignature;
  const value = JSON.stringify(args);
  if (
    sameModel &&
    signature?.value === value &&
    typeof signature.raw === "string" &&
    boundSerializedToolArgumentsForReplay(signature.raw) === signature.raw &&
    JSON.stringify(parseResponsesFreeformInput(signature.raw, format)) === value
  ) {
    return { value: signature.raw, rewritten: false };
  }
  return { value: formatResponsesFreeformInput(args, format), rewritten: true };
}

export function normalizeOpenAIResponsesToolArguments(value: unknown, replayed: unknown): unknown {
  if (isRecord(replayed) && replayed.arguments === value) {
    return value;
  }
  const args = parseJsonObjectPreservingUnsafeIntegers(value);
  return args ? JSON.stringify(args) : value;
}

import { buildAuthHeaders } from "./client";

export interface ParsedSseEvent {
  id?: string;
  event: string;
  data: Record<string, unknown>;
}

/**
 * Parse raw SSE lines incrementally from buffered chunks.
 * Supports `fetch()` streaming with custom `X-API-Key` / `Bearer` headers
 * (unlike browser `EventSource`).
 */
export function parseSseFrame(rawFrame: string): ParsedSseEvent | null {
  const lines = rawFrame.split(/\r?\n/);
  let event = "message";
  let id: string | undefined;
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("id:")) {
      id = line.slice(3).trim();
    } else if (line.startsWith("event:")) {
      event = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (dataLines.length === 0) return null;
  const joined = dataLines.join("\n");
  try {
    return {
      id,
      event,
      data: JSON.parse(joined) as Record<string, unknown>,
    };
  } catch {
    return { id, event, data: { raw: joined } };
  }
}

export async function subscribeTaskEvents(
  taskId: string,
  onEvent: (evt: ParsedSseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`/api/tasks/${encodeURIComponent(taskId)}/events`, {
    method: "GET",
    headers: {
      Accept: "text/event-stream",
      ...buildAuthHeaders(),
    },
    signal,
  });

  if (!resp.ok || !resp.body) {
    throw new Error(`SSE subscription failed with HTTP ${resp.status}`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const frame = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      const parsed = parseSseFrame(frame);
      if (parsed) onEvent(parsed);
      sepIndex = buffer.indexOf("\n\n");
    }
  }
}

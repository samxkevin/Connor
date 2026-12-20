export type Citation = { title: string; section: string; source_path: string };
export type ConnorResult = {
  answer: string;
  citations: Citation[];
  route: string;
  refusal: boolean;
  tools: string[];
  transcript?: string;
  audio_base64?: string;
};

export function parseResult(value: unknown): ConnorResult {
  if (!value || typeof value !== 'object') throw new Error('The helpdesk returned an invalid response');
  const x = value as Record<string, unknown>;
  if (typeof x.answer !== 'string' || typeof x.route !== 'string' || typeof x.refusal !== 'boolean' || !Array.isArray(x.citations) || !Array.isArray(x.tools)) {
    throw new Error('The helpdesk returned an invalid response');
  }
  const validCitations = x.citations.every((c: unknown) => {
    if (!c || typeof c !== 'object') return false;
    const item = c as Record<string, unknown>;
    return typeof item.title === 'string' && typeof item.section === 'string' && (item.source_path === undefined || typeof item.source_path === 'string');
  });
  if (!validCitations || !x.tools.every((t: unknown) => typeof t === 'string')) throw new Error('The helpdesk returned malformed source metadata');
  return x as unknown as ConnorResult;
}

export async function requestConnor(path: string, init: RequestInit): Promise<ConnorResult> {
  const directApi = process.env.NEXT_PUBLIC_API_URL || (process.env.NODE_ENV === 'development' ? 'http://localhost:8000' : '');
  const requestPath = directApi ? `${directApi}${path}` : `/api/connor/${path.replace(/^\/api\//, '')}`;
  const response = await fetch(requestPath, { ...init, signal: AbortSignal.timeout(45000) });
  if (!response.ok) {
    let message = 'Request failed';
    try { const body: unknown = await response.json(); if (body && typeof body === 'object' && typeof (body as {detail?: unknown}).detail === 'string') message = (body as {detail: string}).detail; } catch { /* use safe fallback */ }
    throw new Error(message);
  }
  return parseResult(await response.json());
}

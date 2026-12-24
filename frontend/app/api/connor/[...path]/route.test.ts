import { afterEach, describe, expect, it, vi } from 'vitest';
import { NextRequest } from 'next/server';
import { POST } from './route';

const context = (path: string[]) => ({params: Promise.resolve({path})});

afterEach(() => {
  vi.unstubAllGlobals();
  delete process.env.CONNOR_BACKEND_URL;
  delete process.env.CONNOR_DEMO_ACCESS_TOKEN;
});

describe('server-side Connor proxy', () => {
  it('rejects unsupported path segments without contacting the backend', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const request = new NextRequest('http://localhost/api/connor/admin', {method:'POST', body:'{}'});
    const response = await POST(request, context(['admin']));
    expect(response.status).toBe(404);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('forwards through the server and injects the demo token without exposing it to browser code', async () => {
    process.env.CONNOR_BACKEND_URL = 'https://api.example.test/';
    process.env.CONNOR_DEMO_ACCESS_TOKEN = 'server-only-test-token';
    const fetchMock = vi.fn().mockResolvedValue(new Response('{"answer":"ok"}', {
      status:200, headers:{'content-type':'application/json'},
    }));
    vi.stubGlobal('fetch', fetchMock);
    const request = new NextRequest('http://localhost/api/connor/ask', {
      method:'POST', headers:{'content-type':'application/json'}, body:'{"question":"synthetic"}',
    });
    const response = await POST(request, context(['ask']));
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({answer:'ok'});
    expect(fetchMock).toHaveBeenCalledOnce();
    const [url, options] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('https://api.example.test/api/ask');
    expect(new Headers(options.headers).get('authorization')).toBe('Bearer server-only-test-token');
    expect(options.body).toBeInstanceOf(Buffer);
  });

  it('returns a safe 503 when backend URL is not configured', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const request = new NextRequest('http://localhost/api/connor/ask', {method:'POST', body:'{}'});
    const response = await POST(request, context(['ask']));
    expect(response.status).toBe(503);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

import { type NextRequest, NextResponse } from 'next/server';

export const runtime = 'nodejs';
// Allows sequential Whisper → policy/Claude → TTS calls while remaining below Vercel Hobby's 300s cap.
export const maxDuration = 180;
// Vercel's default function request-body limit is 4.5 MB. Leave headroom for multipart boundaries.
const MAX_VOICE_REQUEST_BYTES = 4 * 1024 * 1024;

async function forward(request: NextRequest, context: {params: Promise<{path: string[]}>}) {
  const {path} = await context.params;
  if (path.length !== 1 || !['ask','voice'].includes(path[0])) return NextResponse.json({detail:'Not found'}, {status:404});
  const backend = process.env.CONNOR_BACKEND_URL;
  if (!backend) return NextResponse.json({detail:'Server-side CONNOR_BACKEND_URL is not configured'}, {status:503});
  const contentLength = Number(request.headers.get('content-length') || 0);
  const maxBytes = path[0] === 'voice' ? MAX_VOICE_REQUEST_BYTES : 16 * 1024;
  if (contentLength > maxBytes) return NextResponse.json({detail:'Request exceeds the demo upload limit'}, {status:413});
  const reader = request.body?.getReader();
  const parts: Uint8Array[] = []; let total = 0;
  if (reader) {
    while (true) {
      const {done,value} = await reader.read(); if (done) break;
      total += value.byteLength;
      if (total > maxBytes) { await reader.cancel(); return NextResponse.json({detail:'Request exceeds the demo upload limit'}, {status:413}); }
      parts.push(value);
    }
  }
  const payload = Buffer.concat(parts.map(part => Buffer.from(part)), total);
  const headers = new Headers({'content-type':request.headers.get('content-type') || 'application/json'});
  // This is a server-side demo access gate, never a NEXT_PUBLIC browser variable.
  if (process.env.CONNOR_DEMO_ACCESS_TOKEN) headers.set('authorization',`Bearer ${process.env.CONNOR_DEMO_ACCESS_TOKEN}`);
  try {
    const response = await fetch(`${backend.replace(/\/$/,'')}/api/${path[0]}`, {method:'POST',headers,body:payload,signal:AbortSignal.timeout(45000),cache:'no-store'});
    const body = await response.arrayBuffer();
    return new NextResponse(body,{status:response.status,headers:{'content-type':response.headers.get('content-type') || 'application/json','cache-control':'no-store'}});
  } catch {
    return NextResponse.json({detail:'CONNOR backend is unavailable'}, {status:502});
  }
}
export const POST = forward;

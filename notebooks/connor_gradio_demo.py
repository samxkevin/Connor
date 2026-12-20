"""Notebook Gradio experience for CONNOR's existing guarded FastAPI service.

Chat, citations, microphone turns and uploaded-audio fallback are presentation
layers only; all answer generation and policy/tool decisions remain in FastAPI.
"""
from __future__ import annotations

import atexit
import base64
import html
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any
from urllib.parse import urlsplit
import wave

import requests
from fastapi import Request, HTTPException

MAX_AUDIO_BYTES = 20 * 1024 * 1024
MIME_TYPES = {
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".webm": "audio/webm",
    ".mp4": "audio/mp4", ".m4a": "audio/mp4", ".ogg": "audio/ogg",
}
_ACTIVE_UI: "ConnorGradioUI | None" = None
_LAUNCH_LOCK = threading.RLock()

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Roboto+Serif:opsz,wght@8..144,400;8..144,500;8..144,600;8..144,700;8..144,800&display=swap');
:root, html[data-connor-theme="light"] {
  color-scheme: light; --bg:#edf3f6; --surface:rgba(255,255,255,.88); --surface-solid:#fff;
  --surface-2:#f4f7f8; --ink:#172a35; --muted:#627783; --line:#d9e4e8;
  --accent:#137c78; --accent-2:#62bca9; --glow:rgba(38,158,145,.16); --user:#e1f2ef;
  --shadow:0 18px 54px rgba(34,64,74,.10); --danger:#a33e42; --good:#247b5c;
}
html[data-connor-theme="dark"] {
  color-scheme: dark; --bg:#000000; --surface:rgba(8,10,11,.91); --surface-solid:#080a0b;
  --surface-2:#101314; --ink:#f4f1ed; --muted:#aaa6a0; --line:#282a2a;
  --accent:#9ad8c9; --accent-2:#c0eadc; --glow:rgba(93,206,177,.18); --user:#14201e;
  --shadow:0 22px 80px rgba(0,0,0,.52); --danger:#ff9b96; --good:#8ee0ad;
}
body, .gradio-container { background:var(--bg)!important; color:var(--ink)!important; font-family:'Roboto Serif',Georgia,serif!important; }
body { background-image:radial-gradient(ellipse at 18% 0%,rgba(66,175,151,.17),transparent 31%),radial-gradient(ellipse at 83% 18%,rgba(78,113,208,.13),transparent 29%),radial-gradient(ellipse at 48% 82%,rgba(190,130,74,.09),transparent 34%),linear-gradient(135deg,transparent 49.8%,rgba(135,159,166,.055) 50%,transparent 50.2%)!important; background-size:auto,auto,auto,36px 36px!important; background-attachment:fixed!important; }
.gradio-container { width:100%!important; max-width:1500px!important; margin:0 auto!important; padding:clamp(12px,2.5vw,34px)!important; overflow-x:hidden!important; background:transparent!important; position:relative; z-index:1; }
body:before { content:''; position:fixed; inset:-20%; z-index:0; pointer-events:none; background:radial-gradient(ellipse at 20% 22%,rgba(49,192,154,.16),transparent 26%),radial-gradient(ellipse at 76% 31%,rgba(85,104,224,.14),transparent 25%),radial-gradient(ellipse at 56% 75%,rgba(226,150,83,.09),transparent 27%); filter:blur(38px); animation:connor-aurora 24s ease-in-out infinite alternate; }
@keyframes connor-aurora { from{transform:translate3d(-2%,1%,0) scale(.98)} to{transform:translate3d(3%,-2%,0) scale(1.05)} }
@media(prefers-reduced-motion:reduce){body:before{animation:none}}
.gradio-container * { font-family:'Roboto Serif',Georgia,serif; box-sizing:border-box; }
.gradio-container > .main, .gradio-container .main, .gradio-container .wrap, .gradio-container .tabs, .gradio-container .tabitem { width:100%!important; max-width:100%!important; min-width:0!important; }
.connor-shell { width:100%;max-width:1380px;margin:0 auto; }
.connor-nav { display:flex;align-items:center;justify-content:space-between;gap:16px;padding:18px 22px;border:1px solid var(--line);border-radius:22px;background:var(--surface);backdrop-filter:blur(18px);box-shadow:var(--shadow); }
.connor-brand {display:flex;align-items:center;gap:12px}.connor-mark {width:40px;height:40px;border-radius:14px;display:grid;place-items:center;color:#fff;background:linear-gradient(140deg,#147c78,#69bfa9);font:800 15px 'Roboto Serif',Georgia,serif;box-shadow:0 8px 24px var(--glow)}
.connor-name {font:800 18px 'Roboto Serif',Georgia,serif;letter-spacing:-.035em;color:var(--ink)}.connor-sub {font-size:12px;color:var(--muted);margin-top:2px}.connor-nav-right {display:flex;align-items:center;gap:12px}.connor-live {font-size:12px;color:var(--good);display:flex;align-items:center;gap:7px}.connor-live:before {content:'';width:7px;height:7px;background:currentColor;border-radius:50%;box-shadow:0 0 0 4px var(--glow)}
#connor-theme-toggle,.connor-control {border:1px solid var(--line);background:var(--surface-2);color:var(--ink);border-radius:12px;padding:10px 13px;font-weight:700;cursor:pointer}
.connor-intro {padding:34px 8px 20px}.connor-eyebrow {font-size:11px;text-transform:uppercase;letter-spacing:.16em;color:var(--accent);font-weight:800}.connor-intro h1 {font:800 clamp(27px,4vw,40px) 'Roboto Serif',Georgia,serif;letter-spacing:-.05em;margin:9px 0;color:var(--ink)}.connor-intro p {color:var(--muted);max-width:700px;font-size:15px;line-height:1.65;margin:0}
.connor-panel {border:1px solid var(--line)!important;border-radius:22px!important;background:var(--surface)!important;box-shadow:var(--shadow)!important;backdrop-filter:blur(14px);padding:18px!important}
.connor-chatbot {border:0!important;background:transparent!important}.connor-chatbot [data-testid="bot"] {background:var(--surface-2)!important;border:1px solid var(--line)!important;border-radius:18px!important;color:var(--ink)!important}.connor-chatbot [data-testid="user"] {background:var(--user)!important;border:1px solid var(--line)!important;border-radius:18px!important;color:var(--ink)!important}
.connor-composer textarea,.connor-composer input {background:var(--surface-solid)!important;border:1px solid var(--line)!important;color:var(--ink)!important;border-radius:15px!important}.connor-primary button {background:linear-gradient(120deg,#147c78,#43a78f)!important;color:white!important;border:0!important;border-radius:14px!important;font-weight:800!important;min-height:48px}.connor-secondary button {border-radius:13px!important;border:1px solid var(--line)!important;background:var(--surface-2)!important;color:var(--ink)!important}
.connor-section-title {font:700 15px 'Roboto Serif',Georgia,serif;color:var(--ink);margin:4px 0 10px}.connor-source-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}.connor-source-card {border:1px solid var(--line);background:var(--surface-2);border-radius:14px;padding:13px}.connor-source-title {font-weight:800;color:var(--ink);font-size:13px}.connor-source-meta {color:var(--muted);font-size:12px;line-height:1.5;margin-top:5px}.connor-pill {display:inline-flex;border-radius:99px;padding:4px 9px;background:var(--glow);color:var(--accent);font-size:11px;font-weight:800;margin-right:5px}.connor-tools {color:var(--muted);font-size:13px;margin-top:10px}.connor-empty-source {color:var(--muted);font-size:13px}
.connor-examples {color:var(--muted);font-size:12px;line-height:1.6}.connor-voice-card {max-width:720px;margin:0 auto;padding:18px;border:1px solid var(--line);border-radius:20px;background:var(--surface-2)}.connor-voice-top {display:flex;justify-content:space-between;align-items:center;gap:12px}.connor-voice-label {font:700 15px 'Roboto Serif',Georgia,serif;color:var(--ink)}.connor-voice-status {font-size:12px;color:var(--muted);max-width:55%;overflow-wrap:anywhere;text-align:right}.connor-voice-status[data-state="listening"],.connor-voice-status[data-state="speaking"] {color:var(--good)}.connor-wave {width:100%;height:90px;display:block;margin:18px 0;border-radius:14px;background:linear-gradient(120deg,var(--glow),transparent)}.connor-voice-actions {display:flex;gap:10px;justify-content:center}.connor-voice-actions button {border-radius:13px;border:1px solid var(--line);padding:11px 18px;background:var(--surface-solid);color:var(--ink);font-weight:800;cursor:pointer}.connor-voice-actions #connor-voice-start {background:linear-gradient(120deg,#147c78,#43a78f);color:white;border:0}.connor-voice-actions button:disabled {opacity:.48;cursor:not-allowed}.connor-voice-log {margin-top:16px;max-height:280px;overflow:auto;display:grid;gap:9px}.connor-voice-line {padding:11px 13px;border-radius:13px;background:var(--surface);border:1px solid var(--line);color:var(--ink);white-space:pre-wrap;line-height:1.5;font-size:13px}.connor-voice-line small {display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.09em;margin-bottom:4px}.connor-voice-error {color:var(--danger)!important}.connor-caution {font-size:12px;color:var(--muted);line-height:1.5;margin-top:12px}
footer {color:var(--muted)!important}
@media(max-width:700px){.gradio-container{padding:10px!important}.connor-nav{padding:14px;border-radius:17px}.connor-sub{display:none}.connor-intro{padding:25px 3px 16px}.connor-panel{padding:12px!important}.connor-voice-card{padding:13px}.connor-voice-top{align-items:flex-start;flex-direction:column}.connor-voice-status{max-width:100%;text-align:left}.connor-nav-right{gap:8px}.connor-live{display:none}}
"""

APP_JS = r"""
() => {
  const root=document.documentElement, key='connor-theme-v1';
  const applyTheme=(v)=>{root.dataset.connorTheme=v;const b=document.getElementById('connor-theme-toggle');if(b)b.textContent=v==='dark'?'☼ Light mode':'☾ Dark mode';};
  const saved=localStorage.getItem(key);applyTheme(saved||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'));
  const bindTheme=()=>{const b=document.getElementById('connor-theme-toggle');if(b&&!b.dataset.bound){b.dataset.bound='1';b.addEventListener('click',()=>{const v=root.dataset.connorTheme==='dark'?'light':'dark';localStorage.setItem(key,v);applyTheme(v);});}};
  const C=window.__connorVoice||(window.__connorVoice={});
  const byId=(id)=>document.getElementById(id);
  function status(text,state){const e=byId('connor-voice-status');if(e){e.textContent=text;e.dataset.state=state||'ready';}}
  function appendLine(who,text){const box=byId('connor-voice-log');if(!box)return;const row=document.createElement('div');row.className='connor-voice-line';const label=document.createElement('small');label.textContent=who;const body=document.createElement('div');body.textContent=text;row.append(label,body);box.appendChild(row);box.scrollTop=box.scrollHeight;}
  function stopPlayback(){if(C.audio){try{C.audio.pause();C.audio.currentTime=0;C.audio.src='';}catch(e){}C.audio=null;}if(C.audioUrl){URL.revokeObjectURL(C.audioUrl);C.audioUrl=null;}}
  async function createSession(){const probe=await fetch('/connor-voice/health',{method:'GET',cache:'no-store',credentials:'same-origin'});if(!probe.ok){const body=(await probe.text()).slice(0,180);throw new Error('Voice routes are not reachable on this Gradio runtime: GET /connor-voice/health returned HTTP '+probe.status+(body?' · '+body:'' )+'. Re-run the final notebook cell and open its newest share URL.');}const r=await fetch('/connor-voice/session',{method:'POST',cache:'no-store',credentials:'same-origin'});if(!r.ok){const body=(await r.text()).slice(0,180);throw new Error('Voice session creation returned HTTP '+r.status+(body?' · '+body:'' )+'. Check the notebook server log and refresh the newest share URL.');}const j=await r.json();if(!j.session_id)throw new Error('Voice service did not create a session.');return j.session_id;}
  function chooseMime(){const m=['audio/webm;codecs=opus','audio/ogg;codecs=opus','audio/mp4','audio/webm'];for(const t of m){try{if(MediaRecorder.isTypeSupported(t))return t;}catch(e){}}return '';}
  function draw(){if(!C.active||!C.analyser)return;const canvas=byId('connor-voice-wave');if(!canvas)return;const ctx=canvas.getContext('2d'),w=canvas.width=canvas.clientWidth*devicePixelRatio,h=canvas.height=canvas.clientHeight*devicePixelRatio;const a=new Uint8Array(C.analyser.fftSize);C.analyser.getByteTimeDomainData(a);let rms=0;for(const x of a){const v=(x-128)/128;rms+=v*v;}rms=Math.sqrt(rms/a.length);ctx.clearRect(0,0,w,h);ctx.strokeStyle=getComputedStyle(root).getPropertyValue('--accent');ctx.lineWidth=2*devicePixelRatio;ctx.beginPath();for(let i=0;i<a.length;i++){const x=i*w/(a.length-1),y=h/2+(a[i]-128)*h*.34/128;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}ctx.stroke();C.rms=rms;C.raf=requestAnimationFrame(draw);}
  function startRecording(){if(!C.active||C.recorder||!C.stream)return;const mime=chooseMime();let rec;try{rec=new MediaRecorder(C.stream,mime?{mimeType:mime,audioBitsPerSecond:64000}:undefined);}catch(e){status('This browser cannot record a supported microphone format.','error');return;}C.recorder=rec;C.chunks=[];C.startedAt=Date.now();rec.ondataavailable=e=>{if(e.data&&e.data.size)C.chunks.push(e.data);};rec.onstop=()=>{const type=rec.mimeType||mime||'application/octet-stream',blob=new Blob(C.chunks,{type});C.recorder=null;C.chunks=[];if(blob.size<256){if(C.active)status('No clear speech detected — listening again','listening');return;}sendTurn(blob,type);};rec.start(200);status('Speech detected · recording','speech');}
  function stopRecording(){if(C.recorder&&C.recorder.state==='recording')try{C.recorder.stop();}catch(e){C.recorder=null;}}
  async function sendTurn(blob,mime){if(!C.active||C.processing)return;C.processing=true;const id=String(++C.turn);status('Processing your request…','processing');const ctl=new AbortController();C.request=ctl;try{const res=await fetch('/connor-voice/turn',{method:'POST',headers:{'Content-Type':mime,'X-Connor-Session':C.session,'X-Connor-Turn':id},body:blob,credentials:'same-origin',signal:ctl.signal});const data=await res.json().catch(()=>({detail:'Voice server returned invalid data.'}));if(!res.ok)throw new Error(data.detail||('Voice request failed (HTTP '+res.status+').'));if(!C.active||id!==String(C.turn))return;if(data.received_audio_bytes!==blob.size)throw new Error('Audio byte-count verification failed. Please try again.');if(data.transcript)appendLine('YOU',data.transcript);if(data.answer){appendLine('CONNOR',data.answer);C.lastAnswer=data.answer;}if(data.citations&&data.citations.length){appendLine('SOURCES',data.citations.map(x=>[x.title,x.section,x.source_path].filter(Boolean).join(' · ')).join('\n'));}appendLine('AGENT ACTIVITY','Route: '+(data.route||'unknown')+' · '+(data.refusal?'Guardrail refusal':'response approved')+' · '+((data.tools&&data.tools.length)?'Tools: '+data.tools.join(', '):'No MCP tools were required.'));if(data.audio_base64){const raw=atob(data.audio_base64),arr=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)arr[i]=raw.charCodeAt(i);const wav=new Blob([arr],{type:data.audio_mime_type||'audio/wav'});C.audioUrl=URL.createObjectURL(wav);C.audio=new Audio(C.audioUrl);C.audio.onplay=()=>status('CONNOR is speaking · speak to interrupt','speaking');C.audio.onended=()=>{stopPlayback();if(C.active)status('Listening for your next question','listening');};await C.audio.play();}else status('Answer ready · listening again','listening');}catch(e){if(e.name!=='AbortError'&&C.active){status(e.message||'Voice request failed.','error');appendLine('VOICE ERROR',e.message||'Voice request failed.');}}finally{C.processing=false;C.request=null;if(C.active&&(!C.audio||C.audio.paused)&&byId('connor-voice-status')?.dataset.state==='processing')status('Listening for your next question','listening');}}
  async function start(){if(C.active)return;status('Requesting microphone permission…','requesting');try{if(!navigator.mediaDevices?.getUserMedia)throw new Error('Microphone capture requires a secure browser origin.');C.session=await createSession();C.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});const AC=window.AudioContext||window.webkitAudioContext;C.ctx=new AC();await C.ctx.resume();C.source=C.ctx.createMediaStreamSource(C.stream);C.analyser=C.ctx.createAnalyser();C.analyser.fftSize=1024;C.source.connect(C.analyser);let calibration=[];const samples=new Uint8Array(C.analyser.fftSize);for(let i=0;i<12;i++){C.analyser.getByteTimeDomainData(samples);let sum=0;for(const x of samples){const v=(x-128)/128;sum+=v*v;}calibration.push(Math.sqrt(sum/samples.length));await new Promise(r=>setTimeout(r,35));}calibration.sort((a,b)=>a-b);C.noiseFloor=Math.max(.003,calibration[Math.floor(calibration.length*.5)]||.003);C.startThreshold=Math.max(.012,C.noiseFloor*3.4);C.stopThreshold=Math.max(.008,C.noiseFloor*1.8);C.bargeThreshold=Math.max(.035,C.noiseFloor*4.5);C.active=true;C.ending=false;C.turn=0;C.speechSince=0;C.silenceSince=0;C.bargeSince=0;const st=byId('connor-voice-start'),en=byId('connor-voice-end');if(st)st.disabled=true;if(en)en.disabled=false;status('Listening · speak naturally','listening');draw();C.vad=setInterval(()=>{if(!C.active||!C.analyser)return;const r=C.rms||0,now=performance.now();if(C.audio&&!C.audio.paused){if(r>C.bargeThreshold){if(!C.bargeSince)C.bargeSince=now;if(now-C.bargeSince>380){stopPlayback();C.bargeSince=0;C.speechSince=now;startRecording();status('Interrupted · listening','interrupted');}}else C.bargeSince=0;return;}if(C.processing)return;if(!C.recorder){if(r>C.startThreshold){if(!C.speechSince){C.speechSince=now;startRecording();}if(now-C.speechSince>120){status('Speech detected · recording','speech');C.silenceSince=0;}}else C.speechSince=0;}else{if(r<C.stopThreshold){if(!C.silenceSince)C.silenceSince=now;if(now-C.silenceSince>720){C.speechSince=0;C.silenceSince=0;stopRecording();}}else C.silenceSince=0;if(C.startedAt&&Date.now()-C.startedAt>18000)stopRecording();}},70);}catch(e){const message=e.message||'Microphone permission failed.';console.error('[CONNOR voice]',message,e);status(message,'error');appendLine('VOICE DIAGNOSTIC',message);if(C.session){fetch('/connor-voice/session/'+encodeURIComponent(C.session),{method:'DELETE',credentials:'same-origin'}).catch(()=>{});C.session='';}stopTracks();}}
  function stopTracks(){if(C.stream)C.stream.getTracks().forEach(t=>{try{t.stop();}catch(e){}});C.stream=null;if(C.source)try{C.source.disconnect();}catch(e){}C.source=null;C.analyser=null;if(C.ctx){C.ctx.close().catch(()=>{});C.ctx=null;}if(C.raf)cancelAnimationFrame(C.raf);if(C.vad)clearInterval(C.vad);C.vad=null;}
  async function end(){if(!C.active&&!C.session)return;C.ending=true;C.active=false;if(C.request)C.request.abort();stopPlayback();if(C.recorder&&C.recorder.state==='recording'){C.recorder.onstop=null;try{C.recorder.stop();}catch(e){}}stopTracks();const sid=C.session;C.session='';if(sid)try{await fetch('/connor-voice/session/'+encodeURIComponent(sid),{method:'DELETE',credentials:'same-origin'});}catch(e){}const st=byId('connor-voice-start'),en=byId('connor-voice-end');if(st)st.disabled=false;if(en)en.disabled=true;status('Session ended · microphone released','ended');C.ending=false;}
  function bindVoice(){const st=byId('connor-voice-start'),en=byId('connor-voice-end');if(st&&!st.dataset.bound){st.dataset.bound='1';st.addEventListener('click',start);}if(en&&!en.dataset.bound){en.dataset.bound='1';en.addEventListener('click',end);}}
  bindTheme();bindVoice();new MutationObserver(()=>{bindTheme();bindVoice();}).observe(document.body,{childList:true,subtree:true});
}
"""


def local_api_url(port: int | str | None = None) -> str:
    raw = os.environ.get("API_PORT", "8000") if port is None else str(port)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("API_PORT must be an integer between 1 and 65535") from exc
    if not 1 <= value <= 65535:
        raise ValueError("API_PORT must be between 1 and 65535")
    return f"http://127.0.0.1:{value}"


def _validate_api_url(url: str) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.port is None or not 1 <= parsed.port <= 65535
            or parsed.username or parsed.password or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        raise ValueError("CONNOR Gradio UI only accepts a loopback FastAPI URL with a valid port.")
    return f"http://127.0.0.1:{parsed.port}"


def _citation_payload(result: dict[str, Any]) -> dict[str, Any]:
    citations = result.get("citations", [])
    if not isinstance(citations, list):
        citations = []
    tools = result.get("tools", [])
    return {
        "citations": [item for item in citations if isinstance(item, dict)],
        "route": result.get("route", "unknown"),
        "refusal": bool(result.get("refusal", False)),
        "tools": tools if isinstance(tools, list) else [],
    }


def _metadata_html(result: dict[str, Any]) -> str:
    meta = _citation_payload(result)
    cards = []
    for item in meta["citations"]:
        title = html.escape(str(item.get("title", "Policy source")))
        section = html.escape(str(item.get("section", "")))
        source = html.escape(str(item.get("source_path", "")))
        cards.append(f'<article class="connor-source-card"><div class="connor-source-title">{title}</div><div class="connor-source-meta">{section}<br>{source}</div></article>')
    source_html = "".join(cards) or '<div class="connor-empty-source">No policy citations were required for this response.</div>'
    tool_text = ", ".join(html.escape(str(x)) for x in meta["tools"]) or "No MCP tools were required."
    refused = "Refusal" if meta["refusal"] else "Answered"
    return (f'<div><div class="connor-section-title">Sources &amp; activity</div>'
            f'<span class="connor-pill">Route: {html.escape(str(meta["route"]))}</span>'
            f'<span class="connor-pill">{refused}</span>'
            f'<div class="connor-source-grid" style="margin-top:10px">{source_html}</div>'
            f'<div class="connor-tools"><b>Agent activity</b> · {tool_text}</div></div>')


class ConnorGradioUI:
    """Build the workspace and callbacks; all business rules remain in FastAPI."""

    def __init__(self, api_url: str | None = None, *, session: Any = requests,
                 gradio_module: Any | None = None, audio_directory: str | Path | None = None):
        self.api_url = _validate_api_url(api_url or local_api_url())
        self.session = session
        self.voice_store = None
        if gradio_module is None:
            import gradio as gradio_module
        self.gr = gradio_module
        self._audio_temp = tempfile.TemporaryDirectory(prefix="connor-gradio-audio-", dir=audio_directory)
        self._audio_path: Path | None = None
        self.blocks = self._build()
        self._install_voice_routes()

    def _build(self):
        gr = self.gr
        kwargs = {"title": "CONNOR · HR & IT helpdesk", "css": CSS}
        try:
            with gr.Blocks(**kwargs, js=APP_JS) as demo:
                self._build_ui(gr)
        except TypeError:
            with gr.Blocks(**kwargs) as demo:
                self._build_ui(gr)
        return demo

    def _build_ui(self, gr):
        gr.HTML("""<div class="connor-shell"><header class="connor-nav"><div class="connor-brand"><div class="connor-mark">C</div><div><div class="connor-name">CONNOR</div><div class="connor-sub">Workplace support, grounded in your policies</div></div></div><div class="connor-nav-right"><button id="connor-theme-toggle" type="button">Theme</button></div></header><section class="connor-intro"><div class="connor-eyebrow">People · Policy · IT</div><h1>Your workplace helpdesk, thoughtfully connected.</h1><p>Ask about HR policies, your demo employee services, or IT support. Answers are routed through CONNOR’s guarded local agent, with sources and real tool activity shown below.</p></section></div>""")
        with gr.Tabs():
            with gr.Tab("Text conversation"):
                with gr.Column(elem_classes=["connor-panel"]):
                    chatbot = gr.Chatbot(type="messages", height=410, show_label=False,
                                         elem_classes=["connor-chatbot"], placeholder="<strong>Start with a question</strong><br>Try annual leave, your leave balance, or assigned IT assets.")
                    with gr.Row():
                        message = gr.Textbox(label="Message CONNOR", placeholder="How do I request annual leave?", lines=2, scale=8, elem_classes=["connor-composer"], container=True)
                        send = gr.Button("Send", variant="primary", scale=1, elem_classes=["connor-primary"])
                    with gr.Row(elem_classes=["connor-examples"]):
                        gr.Markdown("Suggested: **How do I request annual leave?** · **What is my remaining leave balance?** · **What IT assets are assigned to me?**")
                    conversation_meta = gr.HTML(value='<div class="connor-empty-source">Sources and agent activity will appear after a response.</div>')
                    with gr.Accordion("Advanced response details", open=False):
                        details = gr.JSON(label="API metadata")
                    send.click(self.chat_turn, inputs=[message, chatbot], outputs=[chatbot, message, conversation_meta, details])
                    message.submit(self.chat_turn, inputs=[message, chatbot], outputs=[chatbot, message, conversation_meta, details])
            with gr.Tab("Continuous voice"):
                gr.HTML(self._voice_panel_html())
            with gr.Tab("Upload a recording"):
                with gr.Column(elem_classes=["connor-panel"]):
                    gr.Markdown("### Recorded-audio fallback\nUpload one human-recorded question. This path uses the same guarded voice API as live microphone turns.")
                    audio_file = gr.File(label="Audio recording", file_types=[".wav", ".mp3", ".webm", ".ogg", ".mp4", ".m4a"], type="filepath")
                    audio_submit = gr.Button("Transcribe and ask", variant="primary", elem_classes=["connor-primary"])
                    audio_status = gr.Markdown()
                    transcript = gr.Textbox(label="Transcript", lines=2, interactive=False)
                    audio_answer = gr.Markdown(label="CONNOR response")
                    audio_activity = gr.HTML()
                    audio_details = gr.JSON(label="Advanced response details")
                    speech = gr.Audio(label="Spoken response", type="filepath")
                    audio_submit.click(self.submit_audio, inputs=[audio_file], outputs=[audio_status, transcript, audio_answer, audio_activity, audio_details, speech])

    @staticmethod
    def _voice_panel_html() -> str:
        return """<section class="connor-shell"><div class="connor-panel"><div class="connor-voice-card"><div class="connor-voice-top"><div><div class="connor-voice-label">Hands-free conversation</div><div class="connor-caution">Microphone audio is processed locally by the existing speech adapters and guarded CONNOR API.</div></div><div id="connor-voice-status" class="connor-voice-status" data-state="ready" role="status" aria-live="polite">Ready · start when you are</div></div><canvas id="connor-voice-wave" class="connor-wave" aria-label="Live microphone waveform"></canvas><div class="connor-voice-actions"><button id="connor-voice-start" type="button">Start voice session</button><button id="connor-voice-end" type="button" disabled>End session</button></div><div id="connor-voice-log" class="connor-voice-log" aria-live="polite"></div><div class="connor-caution">Allow microphone access when prompted. Pause naturally at the end of each sentence; CONNOR will respond and then listen again. Speak while CONNOR is talking to interrupt playback.</div></div></div></section>"""

    def _install_voice_routes(self):
        app = getattr(self.blocks, "app", None)
        if app is None or not hasattr(app, "add_api_route"):
            return
        from fastapi import Request, HTTPException
        from fastapi.responses import JSONResponse
        from notebooks.voice_sessions import VoiceSessionStore, MAX_RAW_AUDIO_BYTES

        self.voice_store = VoiceSessionStore(turn_handler=self._voice_turn)

        async def voice_health():
            routes = [getattr(route, "path", "") for route in app.routes]
            ready = all(path in routes for path in ("/connor-voice/session", "/connor-voice/turn"))
            print(f"[CONNOR voice] health ready={ready} session_count={self.voice_store.session_count()}", flush=True)
            return JSONResponse({"ready": ready, "route": "/connor-voice/session", "transport": "same-origin", "sessions": self.voice_store.session_count()}, status_code=200 if ready else 503)

        async def create_session():
            print("[CONNOR voice] session create request", flush=True)
            try:
                return JSONResponse({"session_id": self.voice_store.create()})
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from None

        async def end_session(session_id: str):
            return JSONResponse({"ended": self.voice_store.end(session_id)})

        async def voice_turn(request: Request):
            chunks = []
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_RAW_AUDIO_BYTES:
                    raise HTTPException(status_code=413, detail="Voice recording is too large; speak in shorter turns.")
                chunks.append(chunk)
            raw = b"".join(chunks)
            sid = request.headers.get("x-connor-session", "")
            turn = request.headers.get("x-connor-turn", "")
            mime = request.headers.get("content-type", "")
            try:
                result = await __import__("starlette.concurrency", fromlist=["run_in_threadpool"]).run_in_threadpool(
                    self.voice_store.process, sid, turn, raw, mime
                )
                return JSONResponse(result)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from None

        app.add_api_route("/connor-voice/health", voice_health, methods=["GET"], include_in_schema=False)
        app.add_api_route("/connor-voice/session", create_session, methods=["POST"], include_in_schema=False)
        app.add_api_route("/connor-voice/session/{session_id}", end_session, methods=["DELETE"], include_in_schema=False)
        app.add_api_route("/connor-voice/turn", voice_turn, methods=["POST"], include_in_schema=False)
        print("[CONNOR voice] routes registered: GET /connor-voice/health, POST /connor-voice/session, DELETE /connor-voice/session/{session_id}, POST /connor-voice/turn", flush=True)

    def _post(self, endpoint: str, **kwargs):
        token = os.environ.get("DEMO_ACCESS_TOKEN", "")
        headers = dict(kwargs.pop("headers", {}) or {})
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if headers:
            kwargs["headers"] = headers
        return self.session.post(f"{self.api_url}{endpoint}", timeout=(5, 300), **kwargs)

    @staticmethod
    def _error(response: Any) -> str:
        message = "Request failed"
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("detail"), str):
                message = body["detail"][:500]
        except (ValueError, AttributeError):
            pass
        return f"API returned HTTP {getattr(response, 'status_code', 'error')}: {message}"

    @staticmethod
    def _append_history(history: Any, role: str, content: str) -> list[dict[str, str]]:
        current = [dict(item) for item in history if isinstance(item, dict) and item.get("role") in {"user", "assistant"}] if isinstance(history, list) else []
        current.append({"role": role, "content": content})
        return current

    def chat_turn(self, question: str | None, history: Any):
        if not isinstance(question, str) or not question.strip():
            return history or [], "", '<div class="connor-empty-source">Enter a question to start.</div>', {}
        prompt = question.strip()
        transcript = self._append_history(history, "user", prompt)
        try:
            context = [{"role": item["role"], "content": str(item.get("content", ""))[:1000]} for item in (history if isinstance(history, list) else [])[-6:] if isinstance(item, dict) and item.get("role") in {"user", "assistant"}]
            response = self._post("/api/ask", json={"question": prompt, "context": context})
            if not response.ok:
                answer = self._error(response)
                meta: dict[str, Any] = {"route": "error", "refusal": False, "tools": [], "citations": []}
            else:
                result = response.json()
                if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
                    raise ValueError("The local API returned an invalid answer payload.")
                answer, meta = result["answer"], _citation_payload(result)
            return self._append_history(transcript, "assistant", answer), "", _metadata_html(meta), meta
        except requests.RequestException:
            answer = "CONNOR’s local API is unavailable. Check that the helpdesk services are running, then try again."
            return self._append_history(transcript, "assistant", answer), "", _metadata_html({"route": "unavailable", "refusal": False, "tools": [], "citations": []}), {"error": answer}
        except (ValueError, TypeError) as exc:
            answer = f"The helpdesk returned an invalid response: {exc}"
            return self._append_history(transcript, "assistant", answer), "", _metadata_html({"route": "error", "refusal": False, "tools": [], "citations": []}), {"error": answer}

    def _voice_turn(self, raw: bytes, mime_type: str, turn_id: str, context: list[dict[str, str]]) -> dict:
        ext = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".mp4", "audio/mpeg": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav"}.get(mime_type, ".bin")
        response = self._post("/api/voice", files={"file": (f"turn-{turn_id}{ext}", raw, mime_type)}, data={"context_json": json.dumps(context[-6:])})
        if not response.ok:
            raise RuntimeError(self._error(response))
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            raise RuntimeError("The guarded voice API returned an invalid response.")
        encoded = result.get("audio_base64")
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_AUDIO_BYTES + 2) // 3):
            raise RuntimeError("Local speech synthesis returned no audio or exceeded the playback limit.")
        try:
            audio = base64.b64decode(encoded, validate=True)
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if wav.getnframes() <= 0 or wav.getframerate() < 8000:
                    raise ValueError("empty or invalid WAV")
        except (ValueError, wave.Error, EOFError) as exc:
            raise RuntimeError("Local speech synthesis returned invalid WAV audio.") from exc
        if len(audio) > MAX_AUDIO_BYTES:
            raise RuntimeError("Local speech synthesis exceeded the playback limit.")
        return result

    def submit_text(self, question: str | None):
        """Compatibility callback for clients that render a single response rather than chat history."""
        if not isinstance(question, str) or not question.strip():
            return "Enter a question before submitting.", "", {}
        try:
            response = self._post("/api/ask", json={"question": question.strip(), "context": []})
            if not response.ok:
                return self._error(response), "", {}
            result = response.json()
            if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
                raise ValueError("The local API returned an invalid answer payload.")
            return "Request completed through the guarded local API.", result["answer"], _citation_payload(result)
        except requests.RequestException:
            return "CONNOR’s local API is unavailable. Check service startup and API_PORT.", "", {}
        except (ValueError, TypeError):
            return "The helpdesk returned an invalid response.", "", {}

    def _file_path(self, upload: Any) -> Path | None:
        if upload is None:
            return None
        raw_path = getattr(upload, "path", upload)
        return Path(raw_path) if isinstance(raw_path, (str, os.PathLike)) else None

    def _clear_audio(self) -> None:
        if self._audio_path is not None:
            self._audio_path.unlink(missing_ok=True)
            self._audio_path = None

    def submit_audio(self, upload: Any):
        self._clear_audio()
        path = self._file_path(upload)
        if path is None:
            return "Choose an audio file first.", "", "", "", {}, None
        mime = MIME_TYPES.get(path.suffix.lower())
        if mime is None:
            return "Unsupported audio file. Upload WAV, MP3, WebM, OGG, MP4, or M4A.", "", "", "", {}, None
        try:
            size = path.stat().st_size
            if not path.is_file() or size <= 0:
                return "The selected upload is empty or inaccessible.", "", "", "", {}, None
            if size > MAX_AUDIO_BYTES:
                return "Audio upload exceeds the 20 MiB limit.", "", "", "", {}, None
            with path.open("rb") as stream:
                response = self._post("/api/voice", files={"file": (path.name, stream, mime)})
            if not response.ok:
                return self._error(response), "", "", "", {}, None
            result = response.json()
            if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
                raise ValueError("The local API returned an invalid answer payload.")
            transcript = result.get("transcript", "")
            encoded = result.get("audio_base64")
            if not isinstance(transcript, str) or not isinstance(encoded, str) or result.get("audio_mime_type") != "audio/wav":
                raise ValueError("The voice API response is missing its transcript or WAV audio.")
            audio_bytes = base64.b64decode(encoded, validate=True)
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                if wav.getnframes() <= 0:
                    raise ValueError("empty WAV")
            if len(audio_bytes) > MAX_AUDIO_BYTES:
                raise ValueError("Generated speech exceeds the playback size limit.")
            self._audio_path = Path(self._audio_temp.name) / "response.wav"
            self._audio_path.write_bytes(audio_bytes)
            return "Voice request completed through the guarded local API.", transcript, result["answer"], _metadata_html(result), _citation_payload(result), str(self._audio_path)
        except requests.RequestException:
            message = "Could not reach the local FastAPI service. Check service startup and API_PORT."
            return message, "", message, "", {"error": message}, None
        except (ValueError, TypeError, OSError, wave.Error) as exc:
            message = f"Audio processing response was invalid: {exc}"
            return message, "", message, "", {"error": message}, None

    def launch(self):
        raw_port = os.environ.get("GRADIO_SERVER_PORT", "").strip()
        if raw_port:
            try:
                port = int(raw_port)
            except ValueError as exc:
                raise ValueError("GRADIO_SERVER_PORT must be an integer between 1 and 65535") from exc
            if not 1 <= port <= 65535:
                raise ValueError("GRADIO_SERVER_PORT must be between 1 and 65535")
        else:
            port = None
        return self.blocks.launch(
            inline=True, share=True, server_name="127.0.0.1", server_port=port,
            prevent_thread_lock=True, show_error=True, debug=True, quiet=False,
        )

    def close(self) -> None:
        self._clear_audio()
        if self.voice_store is not None:
            self.voice_store.close()
            self.voice_store = None
        try:
            self.blocks.close()
        except (AttributeError, OSError):
            pass
        self._audio_temp.cleanup()


def close_notebook_ui() -> None:
    global _ACTIVE_UI
    with _LAUNCH_LOCK:
        if _ACTIVE_UI is not None:
            _ACTIVE_UI.close()
            _ACTIVE_UI = None


def launch_notebook_ui(api_url: str | None = None, **kwargs: Any):
    """Replace the prior notebook server, then launch an inline, non-shared UI."""
    global _ACTIVE_UI
    with _LAUNCH_LOCK:
        close_notebook_ui()
        ui = ConnorGradioUI(api_url=api_url, **kwargs)
        try:
            ui.launch()
        except Exception:
            ui.close()
            raise
        _ACTIVE_UI = ui
        return ui.blocks


atexit.register(close_notebook_ui)

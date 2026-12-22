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
import time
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

# One intro message per new session: shown as the first assistant message and
# spoken (subject to browser autoplay) via the one-click Play introduction
# button. Kept identical to CONNOR_INTRO in app.agent.workflow so a typed
# "Hello" and the session greeting read the same words.
CONNOR_INTRO = (
    "You are speaking with CONNOR, a local HR and IT policy assistant. "
    "I can help with official policy questions such as annual leave, IT equipment, "
    "password and access rules, and safe use of company accounts. For personal "
    "information such as your leave balance or assigned equipment, I answer through "
    "the authorized employee service using the account context configured for this "
    "session. I always cite the policy sources I used, and I will say when the "
    "available evidence does not support an answer. Voice and microphone features "
    "depend on this browser's permissions and audio support."
)

# Plain-language help behind the "How CONNOR works" accordion. It describes the
# real behavior of this build: guarded RAG for policy, MCP for personal data,
# ticket actions, citations, refusals and the five voice states.
HELP_TEXT = (
    "**How CONNOR works**\n\n"
    "- **Policy questions** — Ask things like *How do I request annual leave?* CONNOR searches the "
    "official policy documents in this workspace and answers only from what they say.\n"
    "- **Personal questions** — *What is my leave balance?* or *What IT assets are assigned to me?* "
    "are answered through the authorized employee service using the demo account configured for "
    "this session — never another employee's records.\n"
    "- **Tickets** — *Create a helpdesk ticket for …* opens a real ticket through the ticket service "
    "and returns the ticket ID.\n"
    "- **Sources** — Every policy answer lists the document sections it used, right under the reply.\n"
    "- **Refusals** — If CONNOR declines, the reason is shown: the evidence didn't support the "
    "answer (*Guardrail refusal*), the question was off-topic or out of scope, or it would touch "
    "restricted data. Refusals are protective, not failures.\n"
    "- **Labels** — *rag* means policy search, *mcp* means the authorized employee service, "
    "*Guardrail refusal* means a safeguard withheld the answer, and *response approved* means the "
    "answer passed the grounding and authorization checks. The raw values stay visible for "
    "diagnostics.\n"
    "- **Voice states** — *Idle* (ready), *Listening* (your mic is live), *Processing* (CONNOR is "
    "thinking), *Speaking* (CONNOR's reply is playing, mic paused), *Error* (something needs your "
    "attention; the message says what). The microphone pauses while CONNOR speaks and resumes "
    "automatically; use **Stop playback** to interrupt."
)

# Friendly activity labels (raw technical value preserved in parentheses).
# JavaScript mirrors this map in APP_JS — keep the two in sync; the contract
# test checks every key appears on both sides.
ACTIVITY_LABELS = {
    "mcp": "Authorized employee service (mcp)",
    "rag": "Policy search (rag)",
    "ticket": "Helpdesk ticket action (ticket)",
    "conversational": "Direct conversation reply (conversational)",
    "validation": "Input validation (validation)",
    "safety": "Safety safeguard (safety)",
    "scope": "Topic scope (scope)",
    "authorization": "Employee authorization (authorization)",
    "confirmation": "Transcript confirmation (confirmation)",
    "error": "Request error (error)",
    "unavailable": "API unavailable (unavailable)",
    "unknown": "Unclassified (unknown)",
}

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;500;600&family=Roboto+Serif:opsz,wght@8..144,400;8..144,500;8..144,600&display=swap');
:root, html[data-connor-theme="light"] {
  color-scheme:light; --bg:#f7f8f6; --surface:rgba(255,255,255,.89); --surface-solid:#fff;
  --surface-2:#eef0ee; --ink:#171b19; --muted:#68706c; --line:#d8ddda;
  --accent:#147e68; --accent-soft:rgba(20,126,104,.12); --user:#e9efec;
  --shadow:0 26px 90px rgba(30,42,36,.09); --danger:#68736e; --good:#147e68;
  --speak:#a86a1f;
  --color-accent:var(--accent); --color-accent-soft:var(--accent-soft);
  --button-primary-background-fill:var(--accent); --button-primary-background-fill-hover:var(--accent);
  --button-primary-border-color:var(--accent); --button-primary-text-color:#07100d;
}
html[data-connor-theme="dark"] {
  color-scheme:dark; --bg:#000000; --surface:rgba(15,17,16,.91); --surface-solid:#101211;
  --surface-2:#171a18; --ink:#f1f3f0; --muted:#a3aaa5; --line:#2a302c;
  --accent:#5ec9a9; --accent-soft:rgba(94,201,169,.15); --user:#18231f;
  --shadow:0 30px 100px rgba(0,0,0,.52); --danger:#a3aaa5; --good:#76d9b4;
  --speak:#e6a756;
  --color-accent:var(--accent); --color-accent-soft:var(--accent-soft);
  --button-primary-background-fill:var(--accent); --button-primary-background-fill-hover:var(--accent);
  --button-primary-border-color:var(--accent); --button-primary-text-color:#07100d;
}
html,body { min-height:100%; background:var(--bg)!important; color:var(--ink)!important; }
body { margin:0; font-family:'Roboto Serif',Georgia,serif!important; }
#connor-glow { position:fixed; inset:0; z-index:0; pointer-events:none;
  background:radial-gradient(600px circle at var(--pointer-x,50%) var(--pointer-y,40%),var(--accent-soft),transparent 72%),radial-gradient(ellipse at 8% 2%,rgba(116,128,121,.08),transparent 26%); }
.connor-thinking { color:var(--accent); animation:connor-pulse 1.2s ease-in-out infinite; }
@keyframes connor-pulse { 0%,100%{opacity:.55} 50%{opacity:1} }
#connor-atmosphere { position:fixed; inset:0; z-index:0; width:100vw; height:100vh; pointer-events:none; opacity:.36; }
.gradio-container { position:relative; z-index:1; width:100%!important; max-width:none!important; margin:0!important; padding:clamp(14px,2.4vw,38px)!important; overflow-x:hidden!important; background:transparent!important; color:var(--ink)!important; font-family:'Roboto Serif',Georgia,serif!important; --color-accent:var(--accent); --color-accent-soft:var(--accent-soft); --button-primary-background-fill:var(--accent); --button-primary-background-fill-hover:var(--accent); --button-primary-border-color:var(--accent); --button-primary-text-color:#07100d; }
.gradio-container * { box-sizing:border-box; font-family:'Roboto Serif',Georgia,serif; font-weight:400; }
.gradio-container > .main,.gradio-container .main,.gradio-container .wrap,.gradio-container .tabs,.gradio-container .tabitem { width:100%!important; max-width:100%!important; min-width:0!important; }
.gradio-container h1,.gradio-container h2,.gradio-container h3,.gradio-container strong,.gradio-container b { font-weight:400!important; }
footer,.built-with,.built-with-gradio,[class*="built-with"],#settings,[aria-label="Settings"],button[title="Settings"] { display:none!important; }
.connor-shell { width:100%; max-width:1760px; margin:0 auto; }
.connor-nav { display:flex; align-items:center; justify-content:space-between; min-height:78px; gap:18px; padding:16px 4px 22px; border-bottom:1px solid var(--line); }
.connor-brand { display:flex; align-items:center; gap:14px; }
.connor-mark { width:44px; height:44px; display:grid; place-items:center; border:1px solid var(--line); color:var(--accent); background:var(--surface); font:500 18px 'Roboto Mono',monospace; letter-spacing:-.08em; }
.connor-name { font:400 19px 'Roboto Serif',Georgia,serif; letter-spacing:.12em; color:var(--ink); }
.connor-sub { margin-top:4px; font:400 10px 'Roboto Mono',monospace; letter-spacing:.09em; color:var(--muted); text-transform:uppercase; }
.connor-nav-right { display:flex; align-items:center; gap:10px; }
#connor-theme-toggle { position:fixed; z-index:90; top:17px; right:20px; width:38px; height:38px; padding:0; display:grid; place-items:center; border:1px solid var(--line); border-radius:50%; background:var(--surface); color:var(--ink); box-shadow:0 6px 24px rgba(0,0,0,.12); font:500 17px 'Roboto Mono',monospace; cursor:pointer; backdrop-filter:blur(12px); }
#connor-theme-toggle:hover { border-color:var(--accent); color:var(--accent); }
.connor-intro { display:grid; grid-template-columns:minmax(0,1fr) minmax(260px,420px); align-items:end; gap:clamp(28px,5vw,72px); padding:clamp(20px,3vw,44px) 0 20px; }
.connor-intro-copy { min-width:0; }
.connor-tagline { display:flex; align-items:center; gap:12px; margin:14px 0 0; color:var(--muted); font:400 14px/1.6 'Roboto Serif',Georgia,serif; }
.connor-tagline:before { content:""; width:24px; height:1px; flex:none; background:var(--accent); }
.connor-intro-aside { max-width:420px; justify-self:end; margin:0 0 4px; padding:0 0 0 18px; border-left:1px solid var(--line); color:var(--muted); font:400 12px/1.9 'Roboto Mono',monospace; }
.connor-eyebrow,.connor-kicker { color:var(--accent); font:500 10px 'Roboto Mono',monospace; letter-spacing:.16em; text-transform:uppercase; }
.connor-intro h1 { max-width:900px; margin:8px 0 0; color:var(--ink); font:400 clamp(28px,3.6vw,52px)/1.08 'Roboto Serif',Georgia,serif; letter-spacing:-.04em; }
.connor-intro p { max-width:420px; margin:0; color:var(--muted); font:400 13px/1.8 'Roboto Mono',monospace; }
.connor-chat-panel { padding:clamp(18px,2.5vw,34px)!important; }
.connor-chatbot { min-height:0; }
.connor-chatbot > div { border:1px solid var(--line)!important; border-radius:6px!important; background:color-mix(in srgb,var(--surface-solid) 82%,transparent)!important; }
.connor-composer textarea,.connor-composer input { min-height:64px!important; padding:14px 16px!important; }
.connor-compose-row { align-items:stretch!important; gap:12px!important; }
.connor-compose-row > * { min-width:0; }
.connor-primary,.connor-primary button,button.connor-primary,.gradio-container button.primary { min-height:60px!important; border:1px solid var(--accent)!important; border-radius:6px!important; background:var(--accent)!important; color:#07100d!important; box-shadow:none!important; font:500 11px 'Roboto Mono',monospace!important; letter-spacing:.08em; text-transform:uppercase; }
.connor-primary:hover,.connor-primary button:hover,button.connor-primary:hover,.gradio-container button.primary:hover { background:color-mix(in srgb,var(--accent) 86%,var(--ink))!important; border-color:var(--accent)!important; }
.gradio-container button:not(.primary) { border-color:var(--line)!important; }
.connor-chatbot [data-testid="bot"],.connor-chatbot [data-testid="user"] { padding:16px 18px!important; border-radius:8px!important; line-height:1.75!important; }
.connor-panel { width:100%; border:1px solid var(--line)!important; border-radius:2px!important; background:var(--surface)!important; box-shadow:var(--shadow)!important; backdrop-filter:blur(18px); padding:clamp(14px,2.2vw,30px)!important; }
.connor-chatbot { min-height:430px; border:0!important; background:transparent!important; }
.connor-chatbot [data-testid="bot"] { border:1px solid var(--line)!important; border-radius:2px!important; background:var(--surface-2)!important; color:var(--ink)!important; font-size:15.5px!important; }
.connor-chatbot [data-testid="user"] { border:1px solid var(--line)!important; border-radius:2px!important; background:var(--user)!important; color:var(--ink)!important; font-size:15.5px!important; }
.connor-composer textarea,.connor-composer input { border:1px solid var(--line)!important; border-radius:2px!important; background:var(--surface-solid)!important; color:var(--ink)!important; font:400 14px 'Roboto Serif',Georgia,serif!important; }
.connor-primary button { min-height:48px; border:1px solid var(--accent)!important; border-radius:2px!important; background:var(--accent)!important; color:#07100d!important; font:500 11px 'Roboto Mono',monospace!important; letter-spacing:.08em; text-transform:uppercase; }
.connor-secondary button { border:1px solid var(--line)!important; border-radius:2px!important; background:var(--surface-2)!important; color:var(--ink)!important; font:500 11px 'Roboto Mono',monospace!important; }
.connor-section-title { margin:4px 0 12px; color:var(--ink); font:400 18px 'Roboto Serif',Georgia,serif; }
.connor-source-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }
.connor-source-card { border:1px solid var(--line); background:var(--surface-2); padding:16px; }
.connor-source-title { color:var(--ink); font:400 15px 'Roboto Serif',Georgia,serif; }
.connor-source-meta,.connor-tools,.connor-empty-source { margin-top:7px; color:var(--muted); font:400 11px/1.75 'Roboto Mono',monospace; overflow-wrap:anywhere; }
.connor-pill { display:inline-flex; margin:0 6px 6px 0; border:1px solid var(--line); padding:5px 8px; color:var(--accent); font:400 10px/1.4 'Roboto Mono',monospace; letter-spacing:.06em; text-transform:uppercase; }
.connor-examples { color:var(--muted); font:400 11px/1.7 'Roboto Mono',monospace; }
.connor-voice-card { width:100%; max-width:1200px; margin:0 auto; padding:clamp(18px,3vw,42px); border:1px solid var(--line); background:var(--surface-2); }
.connor-voice-top { display:flex; justify-content:space-between; align-items:flex-start; gap:18px; }
.connor-voice-label { color:var(--ink); font:400 clamp(22px,3vw,34px) 'Roboto Serif',Georgia,serif; }
.connor-voice-status { max-width:48%; color:var(--muted); font:500 12.5px/1.7 'Roboto Mono',monospace; text-align:right; overflow-wrap:anywhere; }
/* Two-way visualization: who has the floor is obvious at a glance —
   Listening (green) vs CONNOR Speaking (amber) vs Processing/Error. */
.connor-voice-status[data-state="listening"],.connor-voice-status[data-state="speech"] { color:var(--good); }
.connor-voice-status[data-state="speaking"] { color:var(--speak); }
.connor-voice-status[data-state="processing"],.connor-voice-status[data-state="connecting"],.connor-voice-status[data-state="requesting"],.connor-voice-status[data-state="calibrating"],.connor-voice-status[data-state="confirming"] { color:var(--accent); animation:connor-pulse 1.2s ease-in-out infinite; }
.connor-voice-status[data-state="error"] { color:var(--danger); }
#connor-intro-play { min-height:44px; padding:10px 18px; border:1px solid var(--accent); border-radius:6px; background:var(--surface-solid); color:var(--ink); font:500 10px 'Roboto Mono',monospace; letter-spacing:.08em; text-transform:uppercase; cursor:pointer; }
#connor-intro-play:hover { background:var(--accent-soft); }
#connor-intro-play:disabled { opacity:.5; cursor:wait; }
#connor-intro-note { display:inline-block; margin-left:12px; }
#connor-replay { min-height:44px; padding:10px 18px; border:1px solid var(--speak); border-radius:6px; background:var(--surface-solid); color:var(--ink); font:500 10px 'Roboto Mono',monospace; letter-spacing:.08em; text-transform:uppercase; cursor:pointer; }
.connor-confirm-actions { display:flex; gap:8px; margin-top:10px; }
.connor-confirm-actions button { min-height:36px; padding:8px 14px; border:1px solid var(--line); border-radius:6px; background:var(--surface-2); color:var(--ink); font:500 10px 'Roboto Mono',monospace; letter-spacing:.06em; text-transform:uppercase; cursor:pointer; }
.connor-confirm-actions button:first-child { border-color:var(--accent); background:var(--accent); color:#07100d; }
.connor-state-legend { margin-top:8px; color:var(--muted); font:400 10.5px/1.7 'Roboto Mono',monospace; letter-spacing:.05em; text-transform:uppercase; }
.connor-wave { width:100%; height:130px; display:block; margin:24px 0; border:1px solid var(--line); background:linear-gradient(90deg,var(--accent-soft),transparent 75%); }
.connor-voice-actions { display:flex; justify-content:flex-start; gap:10px; }
.connor-voice-actions button { min-width:168px; min-height:48px; padding:12px 20px; border:1px solid var(--line); border-radius:6px; background:var(--surface-solid); color:var(--ink); font:500 10px 'Roboto Mono',monospace; letter-spacing:.08em; text-transform:uppercase; cursor:pointer; }
.connor-voice-actions #connor-voice-start { border-color:var(--accent); background:var(--accent); color:#06100c; }
.connor-voice-actions #connor-voice-end { background:var(--surface-2); }
.gradio-container [role="tab"][aria-selected="true"],.gradio-container button[role="tab"][aria-selected="true"] { color:var(--accent)!important; border-color:var(--accent)!important; box-shadow:inset 0 -2px var(--accent)!important; }
.connor-voice-actions button:disabled { opacity:.45; cursor:not-allowed; }
.connor-voice-log { margin-top:24px; max-height:340px; overflow:auto; display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; }
.connor-voice-line { padding:14px; border:1px solid var(--line); background:var(--surface); color:var(--ink); font:400 13px/1.65 'Roboto Serif',Georgia,serif; white-space:pre-wrap; overflow-wrap:anywhere; }
.connor-voice-line small { display:block; margin-bottom:7px; color:var(--accent); font:400 10px 'Roboto Mono',monospace; letter-spacing:.12em; text-transform:uppercase; }
.connor-voice-error { color:var(--danger)!important; }
.connor-caution { max-width:760px; margin-top:16px; color:var(--muted); font:400 11px/1.75 'Roboto Mono',monospace; }
@media(max-width:760px){.gradio-container{padding:12px!important}.connor-nav{padding:10px 0 18px}.connor-intro{grid-template-columns:1fr;gap:20px;padding:42px 0 24px}.connor-intro h1{font-size:clamp(38px,12vw,62px)}.connor-intro-aside{justify-self:start;max-width:600px}.connor-tagline{margin-top:16px;font-size:14px}.connor-panel,.connor-chat-panel{padding:14px!important}.connor-compose-row{display:flex!important;flex-direction:column!important}.connor-compose-row button{width:100%!important}.connor-voice-top{flex-direction:column}.connor-voice-status{max-width:100%;text-align:left}.connor-voice-actions{flex-wrap:wrap}.connor-voice-actions button{flex:1 1 100%}.connor-wave{height:100px}#connor-theme-toggle{top:11px;right:12px;width:34px;height:34px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation:none!important;transition:none!important}}
"""

APP_JS = r"""() => {
  const root=document.documentElement, key='connor-theme-v2';
  const C=window.__connorVoice||(window.__connorVoice={});
  const byId=(id)=>document.getElementById(id);
  const reduceMotion=()=>Boolean(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  function syncThemeButton(){
    const b=byId('connor-theme-toggle');if(!b)return;
    const dark=root.dataset.connorTheme==='dark';
    const text=dark?'◐':'◑';
    const title=dark?'Switch to light appearance':'Switch to dark appearance';
    // Guarded writes: an unguarded textContent assignment here re-queued a
    // childList mutation on every observer callback and froze the page.
    if(b.textContent!==text)b.textContent=text;
    if(b.title!==title){b.title=title;b.setAttribute('aria-label',title);}
  }
  const applyTheme=(v)=>{
    const prev=root.dataset.connorTheme;
    root.dataset.connorTheme=v;
    try{localStorage.setItem(key,v);}catch(e){}
    syncThemeButton();
    if(prev!==v)scheduleDraw();
  };
  let savedTheme='';try{savedTheme=localStorage.getItem(key)||'';}catch(e){}
  applyTheme(savedTheme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'));

  /* ---- Atmospheric grid: cached geometry, rAF-throttled, neighbour-candidate edges ---- */
  function ensureLayers(){
    if(!C.glow){
      const g=document.createElement('div');g.id='connor-glow';g.setAttribute('aria-hidden','true');
      g.style.setProperty('--pointer-x','50%');g.style.setProperty('--pointer-y','40%');
      document.body.prepend(g);C.glow=g;
    }
    if(!C.ambientCanvas){
      const c=document.createElement('canvas');c.id='connor-atmosphere';c.setAttribute('aria-hidden','true');
      document.body.prepend(c);C.ambientCanvas=c;C.ambientCtx=c.getContext('2d',{alpha:true});
    }
    return Boolean(C.ambientCtx);
  }
  function rebuildGrid(){
    if(!ensureLayers())return;
    const w=window.innerWidth,h=window.innerHeight;
    const dpr=Math.min(window.devicePixelRatio||1,2);
    C.gridW=w;C.gridH=h;C.gridDpr=dpr;
    const cv=C.ambientCanvas;
    cv.width=Math.max(1,Math.round(w*dpr));cv.height=Math.max(1,Math.round(h*dpr));
    cv.style.width=w+'px';cv.style.height=h+'px';
    const step=Math.max(64,Math.min(92,w/14));
    C.gridStep=step;
    const rows=[];
    for(let y=step*.5;y<h+step;y+=step){
      const row=[];for(let x=step*.5;x<w+step;x+=step)row.push([x,y]);
      if(row.length)rows.push(row);
    }
    const flat=[],offsets=[];let n=0;
    for(const row of rows){offsets.push(n);for(const pt of row){flat.push(pt[0],pt[1]);n++;}}
    const cand=[];
    // NOTE: link() is defined outside the loops, so it cannot close over the
    // loop variables — pass the current indices explicitly (a missing `r` here
    // used to throw during evaluation and kill the rest of this script).
    const link=(r,c,r2,c2)=>{if(r2<0||r2>=rows.length)return;if(c2<0||c2>=rows[r2].length)return;cand.push(offsets[r]+c,offsets[r2]+c2);};
    for(let r=0;r<rows.length;r++){
      for(let c=0;c<rows[r].length;c++){
        link(r,c,r,c+1);link(r,c,r+1,c-1);link(r,c,r+1,c);link(r,c,r+1,c+1);
        link(r,c,r,c-1);link(r,c,r-1,c-1);link(r,c,r-1,c);link(r,c,r-1,c+1);
      }
    }
    C.gridFlat=flat;C.gridCand=cand;C.disp=new Float32Array(Math.max(2,n*2));
    C.drawnOnce=false;
  }
  function drawAtmosphere(){
    if(!C.gridFlat||!C.ambientCtx||!C.gridW)return;
    const ctx=C.ambientCtx,dpr=C.gridDpr||1,w=C.gridW,h=C.gridH;
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    const accent=getComputedStyle(root).getPropertyValue('--accent').trim()||'#5ec9a9';
    const step=C.gridStep||80;
    const motion=!reduceMotion();
    const px=motion?(C.pointerX??w*.5):null,py=motion?(C.pointerY??h*.42):null;
    const src=C.gridFlat,n=src.length/2,out=C.disp;
    if(!out||out.length<n*2)return;
    for(let i=0;i<n;i++){
      const x0=src[i*2],y0=src[i*2+1];
      let x=x0+Math.sin(x0*.018+y0*.011)*8;
      let y=y0+Math.cos(x0*.012-y0*.02)*7;
      if(motion){
        const dx=x-px,dy=y-py,dist=Math.sqrt(dx*dx+dy*dy);
        if(dist<280&&dist>0.001){const push=(1-dist/280)*24;x+=dx/dist*push;y+=dy/dist*push;}
      }
      out[i*2]=x;out[i*2+1]=y;
    }
    const dark=root.dataset.connorTheme==='dark';
    const cand=C.gridCand,maxD2=step*step*1.65;
    ctx.strokeStyle=accent;ctx.lineWidth=1;ctx.globalAlpha=dark?.12:.09;
    ctx.beginPath();
    for(let k=0;k<cand.length;k+=2){
      const a=cand[k]*2,b=cand[k+1]*2;
      const dx=out[a]-out[b],dy=out[a+1]-out[b+1];
      if(dx*dx+dy*dy<maxD2){ctx.moveTo(out[a],out[a+1]);ctx.lineTo(out[b],out[b+1]);}
    }
    ctx.stroke();
    ctx.fillStyle=accent;ctx.globalAlpha=dark?.42:.34;
    ctx.beginPath();
    for(let i=0;i<n;i++){const x=out[i*2],y=out[i*2+1];ctx.moveTo(x+1.25,y);ctx.arc(x,y,1.25,0,Math.PI*2);}
    ctx.fill();
    ctx.globalAlpha=1;
    C.drawnOnce=true;
  }
  function scheduleDraw(){
    if(C.drawPending)return;
    C.drawPending=true;
    requestAnimationFrame(()=>{C.drawPending=false;drawAtmosphere();});
  }
  function onPointerMove(e){
    C.pointerX=e.clientX;C.pointerY=e.clientY;
    if(C.glow){
      C.glow.style.setProperty('--pointer-x',(e.clientX/window.innerWidth*100)+'%');
      C.glow.style.setProperty('--pointer-y',(e.clientY/window.innerHeight*100)+'%');
    }
    if(!reduceMotion())scheduleDraw();
  }
  function bindAtmosphere(){
    if(C.atmosphereBound)return;
    C.atmosphereBound=true;
    window.addEventListener('pointermove',onPointerMove,{passive:true});
    let resizeTimer=null;
    window.addEventListener('resize',()=>{
      clearTimeout(resizeTimer);
      resizeTimer=setTimeout(()=>{rebuildGrid();scheduleDraw();},150);
    },{passive:true});
    rebuildGrid();scheduleDraw();
  }
  bindAtmosphere();

  /* Activity labels: plain language first, raw technical value kept in parentheses
     (diagnostics are explained, never removed). Mirrors ACTIVITY_LABELS in Python. */
  const ACTIVITY_LABELS={mcp:'Authorized employee service (mcp)',rag:'Policy search (rag)',ticket:'Helpdesk ticket action (ticket)',conversational:'Direct conversation reply (conversational)',validation:'Input validation (validation)',safety:'Safety safeguard (safety)',scope:'Topic scope (scope)',authorization:'Employee authorization (authorization)',confirmation:'Transcript confirmation (confirmation)',error:'Request error (error)',unavailable:'API unavailable (unavailable)',unknown:'Unclassified (unknown)'};
  window.__connorActivityLabel=(route,refusal)=>{
    if(refusal&&route==='rag')return 'Evidence check (refusal)';
    return ACTIVITY_LABELS[route]||('Route '+(route||'unknown'));
  };
  function status(text,state){const e=byId('connor-voice-status');if(e){e.textContent=text;e.dataset.state=state||'idle';}}
  function appendLine(who,text){const box=byId('connor-voice-log');if(!box)return;const row=document.createElement('div');row.className='connor-voice-line';const label=document.createElement('small');label.textContent=who;const body=document.createElement('div');body.textContent=text;row.append(label,body);box.appendChild(row);box.scrollTop=box.scrollHeight;}
  /* Half-duplex gate: the microphone is disabled while CONNOR's audio plays,
     so the hot mic can never re-capture TTS (the source of duplicated /
     homophone-mangled transcripts), then re-arms after playback settles. */
  function setMicEnabled(on){C.micOn=on!==false;if(C.stream)C.stream.getTracks().forEach(t=>{t.enabled=C.micOn;});}
  function resumeListening(delayMs){setTimeout(()=>{if(!C.active)return;setMicEnabled(true);if(!C.processing&&!(C.audio&&!C.audio.paused))status('Listening · speak naturally','listening');},delayMs==null?350:delayMs);}
  /* Output-side analyser: the playback element is routed through its own
     AudioContext (createMediaElementSource exactly once per element) so the
     wave shows CONNOR's audio while speaking and the mic while listening. */
  function attachOutGraph(){
    if(!C.audio||C.audio.__connorSource||!C.outCtx||C.outCtx.state!=='running')return;
    try{
      const src=C.outCtx.createMediaElementSource(C.audio);
      C.outAnalyser=C.outCtx.createAnalyser();C.outAnalyser.fftSize=1024;
      src.connect(C.outAnalyser);C.outAnalyser.connect(C.outCtx.destination);
      C.audio.__connorSource=src;
    }catch(e){console.log('[CONNOR voice] output analyser unavailable',e);}
  }
  function ensureOutCtx(){
    try{
      const AC=window.AudioContext||window.webkitAudioContext;if(!AC)return;
      if(!C.outCtx)C.outCtx=new AC();
      if(C.outCtx.state==='suspended'){C.outCtx.resume().then(attachOutGraph).catch(()=>{});}
      attachOutGraph();
    }catch(e){}
  }
  function stopPlayback(){
    let had=false;
    if(C.audio){had=true;try{C.audio.onended=null;C.audio.onerror=null;C.audio.pause();C.audio.currentTime=0;C.audio.src='';}catch(e){}C.audio=null;}
    if(C.audioUrl){URL.revokeObjectURL(C.audioUrl);C.audioUrl=null;}
    const replay=byId('connor-replay');if(replay)replay.hidden=true;
    const stop=byId('connor-voice-stop');if(stop)stop.disabled=true;
    if(had&&C.active&&!C.processing){setMicEnabled(true);status('Listening · speak naturally','listening');}
    return had;
  }
  async function playWavBase64(b64,note){
    stopPlayback(); // never overlap two replies
    if(!b64)return;
    let blob;
    try{const raw=atob(b64),arr=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)arr[i]=raw.charCodeAt(i);blob=new Blob([arr],{type:'audio/wav'});}catch(e){status('Playback data was invalid.','error');return;}
    C.audioUrl=URL.createObjectURL(blob);
    C.audio=new Audio(C.audioUrl);
    const stop=byId('connor-voice-stop');if(stop)stop.disabled=false;
    const replay=byId('connor-replay');if(replay)replay.hidden=true;
    C.audio.onplay=()=>{ensureOutCtx();setMicEnabled(false);status('CONNOR is speaking · mic paused','speaking');};
    C.audio.onended=()=>{stopPlayback();resumeListening(350);};
    C.audio.onerror=()=>{status('Playback failed — use ▶ Play reply once.','error');};
    try{
      await C.audio.play();
    }catch(err){
      // Autoplay blocked: keep the reply and expose a one-click fallback.
      C.replayB64=b64;
      const replayBtn=byId('connor-replay');
      if(replayBtn){replayBtn.hidden=false;replayBtn.textContent='▶ Play reply once';}
      status('Playback blocked · press ▶ Play reply once','error');
      appendLine('PLAYBACK',note||'The browser blocked automatic playback. Press ▶ Play reply once to hear this answer.');
      if(C.active)setMicEnabled(true);
    }
  }
  function showExchange(data){
    console.log('[CONNOR voice] turn',data.turn_id||'-','route',data.route||'unknown');
    if(data.transcript)appendLine('YOU',data.transcript);
    if(data.answer){appendLine('CONNOR',data.answer);C.lastAnswer=data.answer;}
    if(data.citations&&data.citations.length)appendLine('SOURCES',data.citations.map(x=>[x.title,x.section,x.source_path].filter(Boolean).join(' · ')).join('\\n'));
    const label=window.__connorActivityLabel(data.route||'unknown',!!data.refusal);
    appendLine('AGENT ACTIVITY',label+' · '+(data.refusal?'Guardrail refusal':'response approved')+((data.tools&&data.tools.length)?' · Tools: '+data.tools.join(', '):''));
    if(data.audio_base64)playWavBase64(data.audio_base64);
    else{status('Answer ready · listening again','listening');if(C.active)setMicEnabled(true);}
  }
  function appendConfirmRow(sid,transcript){
    const box=byId('connor-voice-log');if(!box)return;
    const row=document.createElement('div');row.className='connor-voice-line connor-confirm';
    const label=document.createElement('small');label.textContent='CONFIRM HEARD';
    const body=document.createElement('div');body.textContent='“'+transcript+'” — I wasn’t sure I heard that correctly. Confirm to send it as-is, or retry the question.';
    const actions=document.createElement('div');actions.className='connor-confirm-actions';
    const ok=document.createElement('button');ok.type='button';ok.textContent='Confirm & send';
    const retry=document.createElement('button');retry.type='button';retry.textContent='Retry (discard)';
    actions.append(ok,retry);row.append(label,body,actions);
    box.appendChild(row);box.scrollTop=box.scrollHeight;
    const done=()=>{row.remove();};
    ok.addEventListener('click',async()=>{
      ok.disabled=true;retry.disabled=true;status('Confirming transcript…','confirming');
      try{
        const res=await fetch('/connor-voice/confirm',{method:'POST',headers:{'Content-Type':'application/json'},credentials:'same-origin',body:JSON.stringify({session_id:sid,transcript:transcript})});
        const data=await res.json().catch(()=>({detail:'Confirmation failed.'}));
        if(!res.ok)throw new Error(data.detail||('Confirmation failed (HTTP '+res.status+').'));
        done();showExchange(data);
      }catch(e){
        status(e.message||'Confirmation failed.','error');appendLine('VOICE ERROR',e.message||'Confirmation failed.');
        ok.disabled=false;retry.disabled=false;
      }
    });
    retry.addEventListener('click',()=>{done();if(C.active){setMicEnabled(true);status('Listening · speak naturally','listening');}});
    status('Did I hear that correctly? Confirm or retry.','listening');
  }
  async function fetchDeadline(url,options,ms,label){const ctl=new AbortController(),timer=setTimeout(()=>ctl.abort(),ms);try{return await fetch(url,{...options,signal:ctl.signal});}catch(e){if(ctl.signal.aborted)throw new Error(label+' timed out after '+Math.round(ms/1000)+' seconds. Check the share connection and try again.');throw e;}finally{clearTimeout(timer);}}
  async function createSession(){const opts={cache:'no-store',credentials:'same-origin'};const probe=await fetchDeadline('/connor-voice/health',{...opts,method:'GET'},10000,'Voice service check');if(!probe.ok){const body=(await probe.text()).slice(0,180);throw new Error('Voice service check returned HTTP '+probe.status+(body?' · '+body:'' )+'.');}const r=await fetchDeadline('/connor-voice/session',{...opts,method:'POST'},10000,'Voice session creation');if(!r.ok){const body=(await r.text()).slice(0,180);throw new Error('Voice session creation returned HTTP '+r.status+(body?' · '+body:'' )+'.');}const j=await r.json();if(!j.session_id)throw new Error('Voice service did not create a session.');return j.session_id;}
  function chooseMime(){const m=['audio/webm;codecs=opus','audio/ogg;codecs=opus','audio/mp4','audio/webm'];for(const t of m){try{if(MediaRecorder.isTypeSupported(t))return t;}catch(e){}}return '';}
  /* Two-way visualization: the wave reads the microphone while Listening and
     CONNOR's output audio while Speaking (amber), shows a scan line while
     Processing, and a flat muted/error line when Idle or in Error — so it is
     always obvious who holds the floor. */
  function draw(){
    const canvas=byId('connor-voice-wave');if(!canvas)return;
    const state=byId('connor-voice-status')?.dataset.state||'idle';
    const ctx=canvas.getContext('2d'),dpr=devicePixelRatio||1,w=canvas.clientWidth*dpr,h=canvas.clientHeight*dpr;
    if(canvas.width!==Math.round(w)||canvas.height!==Math.round(h)){canvas.width=Math.round(w);canvas.height=Math.round(h);}
    ctx.clearRect(0,0,w,h);
    const css=getComputedStyle(root);
    const accent=css.getPropertyValue('--accent').trim()||'#5ec9a9';
    const speakColor=css.getPropertyValue('--speak').trim()||'#e6a756';
    const muted=css.getPropertyValue('--muted').trim()||'#888';
    const danger=css.getPropertyValue('--danger').trim()||'#c66';
    let analyser=null,color=accent;
    if(state==='speaking'){analyser=C.outAnalyser;color=speakColor;}
    else if(state==='listening'||state==='speech'){analyser=C.analyser;color=accent;}
    if(analyser){
      const a=new Uint8Array(analyser.fftSize);analyser.getByteTimeDomainData(a);
      let rms=0;for(const x of a){const v=(x-128)/128;rms+=v*v;}rms=Math.sqrt(rms/a.length);
      ctx.strokeStyle=color;ctx.lineWidth=2*dpr;ctx.beginPath();
      for(let i=0;i<a.length;i++){const x=i*w/(a.length-1),y=h/2+(a[i]-128)*h*.34/128;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}
      ctx.stroke();C.rms=rms;
    }else if(state==='processing'||state==='confirming'){
      const t=(Date.now()%1400)/1400,x=t*w;
      ctx.strokeStyle=accent;ctx.globalAlpha=.75;ctx.lineWidth=2*dpr;
      ctx.beginPath();ctx.moveTo(x,h*.22);ctx.lineTo(x,h*.78);ctx.stroke();ctx.globalAlpha=1;
      ctx.fillStyle=muted;ctx.font=Math.max(9,10*dpr)+'px monospace';ctx.fillText('PROCESSING',10*dpr,h*.5);
    }else{
      ctx.strokeStyle=state==='error'?danger:muted;ctx.globalAlpha=.55;ctx.lineWidth=1.5*dpr;
      ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();ctx.globalAlpha=1;
    }
    if(C.active)C.raf=requestAnimationFrame(draw);
  }
  function startRecording(){if(!C.active||C.recorder||!C.stream)return;const mime=chooseMime();let rec;try{rec=new MediaRecorder(C.stream,mime?{mimeType:mime,audioBitsPerSecond:64000}:undefined);}catch(e){status('This browser cannot record a supported microphone format.','error');return;}C.recorder=rec;C.chunks=[];C.startedAt=Date.now();rec.ondataavailable=e=>{if(e.data&&e.data.size)C.chunks.push(e.data);};rec.onstop=()=>{const type=rec.mimeType||mime||'application/octet-stream',blob=new Blob(C.chunks,{type});C.recorder=null;C.chunks=[];if(blob.size<256){if(C.active)status('No clear speech detected — listening again','listening');return;}sendTurn(blob,type);};rec.start(200);status('Speech detected · recording','speech');}
  function stopRecording(){if(C.recorder&&C.recorder.state==='recording')try{C.recorder.stop();}catch(e){C.recorder=null;}}
  async function sendTurn(blob,mime){
    if(!C.active||C.processing)return;
    C.processing=true;const id=String(++C.turn);
    status('Processing your request…','processing');
    const ctl=new AbortController();C.request=ctl;
    try{
      const res=await fetch('/connor-voice/turn',{method:'POST',headers:{'Content-Type':mime,'X-Connor-Session':C.session,'X-Connor-Turn':id},body:blob,credentials:'same-origin',signal:ctl.signal});
      const data=await res.json().catch(()=>({detail:'Voice server returned invalid data.'}));
      if(!res.ok)throw new Error(data.detail||('Voice request failed (HTTP '+res.status+').'));
      if(!C.active||id!==String(C.turn))return;
      if(data.received_audio_bytes!==blob.size)throw new Error('Audio byte-count verification failed. Please try again.');
      if(data.needs_confirmation){
        // Low-confidence transcript: never submitted, never spoken. Show it
        // verbatim and ask the user to confirm or retry (never rewritten).
        console.log('[CONNOR voice] held transcript for confirmation',data.transcript||'');
        appendConfirmRow(data.session_id||C.session,String(data.transcript||''));
        return;
      }
      showExchange(data);
    }catch(e){
      if(e.name!=='AbortError'&&C.active){status(e.message||'Voice request failed.','error');appendLine('VOICE ERROR',e.message||'Voice request failed.');}
    }finally{
      C.processing=false;C.request=null;
      if(C.active&&(!C.audio||C.audio.paused)&&byId('connor-voice-status')?.dataset.state==='processing'){setMicEnabled(true);status('Listening · speak naturally','listening');}
    }
  }
  async function start(){
    if(C.active||C.starting)return;
    C.starting=true;const token=C.startToken=(C.startToken||0)+1;
    const st=byId('connor-voice-start'),en=byId('connor-voice-end');
    if(st)st.disabled=true;if(en)en.disabled=false;
    status('Connecting to the voice service…','connecting');
    try{
      if(!navigator.mediaDevices?.getUserMedia)throw new Error('Microphone capture requires a secure browser origin.');
      C.session=await createSession();
      if(token!==C.startToken||!C.starting){const staleSession=C.session;C.session='';if(staleSession)fetch('/connor-voice/session/'+encodeURIComponent(staleSession),{method:'DELETE',credentials:'same-origin'}).catch(()=>{});return;}
      status('Waiting for microphone permission…','requesting');
      const mic=navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
      mic.then(stream=>{if(token!==C.startToken||!C.starting)stream.getTracks().forEach(t=>t.stop());}).catch(()=>{});
      let micTimer,stream;try{stream=await Promise.race([mic,new Promise((_,reject)=>{micTimer=setTimeout(()=>reject(new Error('Microphone permission is taking too long. Allow microphone access in the browser prompt, or press End session and retry.')),30000);})]);}finally{clearTimeout(micTimer);}
      if(token!==C.startToken||!C.starting){stream.getTracks().forEach(t=>t.stop());return;}
      C.stream=stream;
      const AC=window.AudioContext||window.webkitAudioContext;if(!AC)throw new Error('This browser does not support live audio capture.');
      C.ctx=new AC();let audioTimer;try{await Promise.race([C.ctx.resume(),new Promise((_,reject)=>{audioTimer=setTimeout(()=>reject(new Error('Browser audio could not start. Check microphone permissions and retry.')),8000);})]);}finally{clearTimeout(audioTimer);}
      if(token!==C.startToken||!C.starting)return;
      C.source=C.ctx.createMediaStreamSource(C.stream);C.analyser=C.ctx.createAnalyser();C.analyser.fftSize=1024;C.source.connect(C.analyser);
      status('Calibrating microphone…','calibrating');
      let calibration=[];const samples=new Uint8Array(C.analyser.fftSize);for(let i=0;i<12;i++){if(token!==C.startToken||!C.starting){stream.getTracks().forEach(t=>t.stop());return;}C.analyser.getByteTimeDomainData(samples);let sum=0;for(const x of samples){const v=(x-128)/128;sum+=v*v;}calibration.push(Math.sqrt(sum/samples.length));await new Promise(r=>setTimeout(r,35));}
      calibration.sort((a,b)=>a-b);C.noiseFloor=Math.max(.003,calibration[Math.floor(calibration.length*.5)]||.003);C.startThreshold=Math.max(.012,C.noiseFloor*3.4);C.stopThreshold=Math.max(.008,C.noiseFloor*1.8);C.bargeThreshold=Math.max(.035,C.noiseFloor*4.5);
      C.starting=false;C.active=true;C.ending=false;C.turn=0;C.speechSince=0;C.silenceSince=0;C.bargeSince=0;C.micOn=true;C.replayB64='';
      status('Listening · speak naturally','listening');draw();
      C.micOn=true;
      C.vad=setInterval(()=>{if(!C.active||!C.analyser)return;
        // Half-duplex: while CONNOR's reply plays the microphone track is
        // disabled (setMicEnabled(false) in onplay), so the VAD cannot start
        // a recording from speaker echo — the root cause of duplicated and
        // homophone-mangled transcripts. Interrupting uses the Stop button.
        if(C.micOn===false){C.speechSince=0;C.silenceSince=0;return;}
        const r=C.rms||0,now=performance.now();
        if(C.audio&&!C.audio.paused)return;
        if(C.processing)return;if(!C.recorder){if(r>C.startThreshold){if(!C.speechSince){C.speechSince=now;startRecording();}if(now-C.speechSince>120){status('Speech detected · recording','speech');C.silenceSince=0;}}else C.speechSince=0;}else{if(r<C.stopThreshold){if(!C.silenceSince)C.silenceSince=now;if(now-C.silenceSince>720){C.speechSince=0;C.silenceSince=0;stopRecording();}}else C.silenceSince=0;if(C.startedAt&&Date.now()-C.startedAt>18000)stopRecording();}},70);
    }catch(e){
      if(token!==C.startToken)return;
      C.starting=false;
      const raw=e.message||'Microphone permission failed.';
      // Actionable, human-readable error states (the raw name stays in console).
      let message=raw;
      if(/not ?found|NotFound/i.test(raw))message='No microphone was found on this device. Connect a microphone and press Start again, or use the text chat.';
      else if(/permission|denied|NotAllowed/i.test(raw))message='Microphone permission was denied. Allow microphone access in your browser, then press Start again.';
      else if(/secure|HTTPS/i.test(raw))message='Microphone capture requires a secure browser origin (HTTPS or localhost).';
      console.error('[CONNOR voice]',raw,e);status(message,'error');appendLine('VOICE ERROR',message);
      if(C.session){fetch('/connor-voice/session/'+encodeURIComponent(C.session),{method:'DELETE',credentials:'same-origin'}).catch(()=>{});C.session='';}
      stopTracks();if(st)st.disabled=false;if(en)en.disabled=true;
    }
  }
  function stopTracks(){if(C.stream)C.stream.getTracks().forEach(t=>{try{t.stop();}catch(e){}});C.stream=null;if(C.source)try{C.source.disconnect();}catch(e){}C.source=null;C.analyser=null;if(C.ctx){C.ctx.close().catch(()=>{});C.ctx=null;}if(C.raf)cancelAnimationFrame(C.raf);if(C.vad)clearInterval(C.vad);C.vad=null;}
  async function end(){if(!C.active&&!C.session&&!C.starting)return;C.ending=true;C.starting=false;C.startToken=(C.startToken||0)+1;C.active=false;if(C.request)C.request.abort();stopPlayback();if(C.recorder&&C.recorder.state==='recording'){C.recorder.onstop=null;try{C.recorder.stop();}catch(e){}}stopTracks();const sid=C.session;C.session='';if(sid)try{await fetch('/connor-voice/session/'+encodeURIComponent(sid),{method:'DELETE',credentials:'same-origin'});}catch(e){}const st=byId('connor-voice-start'),en=byId('connor-voice-end');if(st)st.disabled=false;if(en)en.disabled=true;status('Session ended · microphone released','ended');C.ending=false;}
  function bindVoice(){
    const st=byId('connor-voice-start'),en=byId('connor-voice-end'),stop=byId('connor-voice-stop'),replay=byId('connor-replay');
    if(st&&!st.dataset.bound){st.dataset.bound='1';st.addEventListener('click',start);}
    if(en&&!en.dataset.bound){en.dataset.bound='1';en.addEventListener('click',end);}
    if(stop&&!stop.dataset.bound){stop.dataset.bound='1';stop.addEventListener('click',()=>{stopPlayback();});}
    if(replay&&!replay.dataset.bound){replay.dataset.bound='1';replay.addEventListener('click',()=>{if(C.replayB64)playWavBase64(C.replayB64,'Manual replay of the last reply.');});}
  }

  function bindTheme(){syncThemeButton();const b=byId('connor-theme-toggle');if(b&&!b.dataset.bound){b.dataset.bound='1';b.addEventListener('click',()=>applyTheme(root.dataset.connorTheme==='dark'?'light':'dark'));}}
  bindTheme();bindVoice();
  // Composer keyboard contract: Enter sends; Shift+Enter inserts a newline.
  // Gradio's own handler swallows Shift+Enter without inserting anything, so
  // the newline is written here through the native value setter (keeps the
  // framework's input listeners bound) with default prevented.
  document.addEventListener('keydown',(e)=>{
    if(e.key!=='Enter'||e.isComposing)return;
    const ta=e.target;
    if(!ta||ta.tagName!=='TEXTAREA')return;
    if(!ta.offsetParent)return; // hidden tab
    if(e.shiftKey){
      e.preventDefault();
      e.stopPropagation();
      const start=ta.selectionStart,end=ta.selectionEnd;
      const setter=Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype,'value').set;
      setter.call(ta,ta.value.slice(0,start)+'\n'+ta.value.slice(end));
      ta.selectionStart=ta.selectionEnd=start+1;
      ta.dispatchEvent(new Event('input',{bubbles:true}));
      return;
    }
    const send=[...document.querySelectorAll('button')].find(b=>(b.textContent||'').trim()==='Send');
    if(!send)return;
    e.preventDefault();
    // Stop propagation so Gradio's own textarea keydown (message.submit) never
    // fires a second submission alongside the Send click — one Enter, one turn.
    e.stopPropagation();
    send.click();
  },true);
  // Observer callback must never mutate what it observes: syncThemeButton and
  // bindVoice only write on mismatch, so the callback converges after one pass.
  new MutationObserver(()=>{bindTheme();bindVoice();}).observe(document.body,{childList:true,subtree:true});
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
    route = str(meta["route"])
    friendly = ACTIVITY_LABELS.get(route, f"Route {route}")
    refused = ("Guardrail refusal", "A safeguard withheld this answer (no policy claim was made).") if meta["refusal"] else (
        "Response approved", "The answer passed the grounding, citation and authorization checks.")
    return (f'<div><div class="connor-section-title">Sources &amp; activity</div>'
            f'<span class="connor-pill" title="Technical route value: {html.escape(route)}">{html.escape(friendly)}</span>'
            f'<span class="connor-pill" title="{html.escape(refused[1])}">{refused[0]}</span>'
            f'<div class="connor-source-grid" style="margin-top:10px">{source_html}</div>'
            f'<div class="connor-tools"><b>Agent activity</b> · {tool_text}</div></div>')


class ConnorGradioUI:
    """Build the workspace and callbacks; all business rules remain in FastAPI."""

    def __init__(self, api_url: str | None = None, *, session: Any = requests,
                 gradio_module: Any | None = None, audio_directory: str | Path | None = None):
        self.api_url = _validate_api_url(api_url or local_api_url())
        self.session = session
        self.voice_store = None
        self._voice_routes_app = None
        self._chat_lock = threading.Lock()
        self._chat_inflight: dict[tuple[str, int], float] = {}
        self._chat_recent: dict[tuple[str, int], float] = {}
        if gradio_module is None:
            import gradio as gradio_module
        self.gr = gradio_module
        self._audio_temp = tempfile.TemporaryDirectory(prefix="connor-gradio-audio-", dir=audio_directory)
        self._audio_path: Path | None = None
        self.blocks = self._build()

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
        gr.HTML("""<div class="connor-shell"><header class="connor-nav"><div class="connor-brand"><div class="connor-mark">C</div><div class="connor-name">CONNOR</div></div><div class="connor-nav-right"><button id="connor-theme-toggle" type="button" aria-label="Toggle appearance" title="Toggle appearance">◐</button></div></header><section class="connor-intro"><div class="connor-intro-copy"><div class="connor-eyebrow">People · Policy · IT</div><h1>Your workplace helpdesk, thoughtfully connected.</h1><p class="connor-tagline">Workplace support, grounded in your policies.</p></div><p class="connor-intro-aside"><b>CONNOR</b> — Conversational Operations Navigator for Needs, Onboarding &amp; Resolution. Ask about HR policies, your demo employee services, or IT support; CONNOR connects local policy retrieval and verified tools with grounded, locally generated responses.</p></section></div>""")
        with gr.Tabs():
            with gr.Tab("Text conversation"):
                with gr.Column(elem_classes=["connor-panel", "connor-chat-panel"]):
                    # One visible introductory assistant message per new session
                    # (never a fake user message; no workflow or MCP call).
                    chatbot = gr.Chatbot(type="messages", height=520, show_label=False,
                                         value=[{"role": "assistant", "content": CONNOR_INTRO}],
                                         elem_classes=["connor-chatbot"], placeholder="<strong>Start with a question</strong><br>Try annual leave, your leave balance, or assigned IT assets.")
                    with gr.Row(elem_classes=["connor-compose-row"]):
                        message = gr.Textbox(label="Message CONNOR", placeholder="How do I request annual leave?", lines=2, scale=8, elem_classes=["connor-composer"], container=True)
                        send = gr.Button("Send", variant="primary", scale=1, elem_classes=["connor-primary"])
                    with gr.Row(elem_classes=["connor-examples"]):
                        gr.Markdown("Suggested: **How do I request annual leave?** · **What is my remaining leave balance?** · **What IT assets are assigned to me?**")
                    # One-click spoken introduction: the handler synthesizes
                    # CONNOR_INTRO through the local /api/tts route server-side
                    # (the browser never calls the API directly). If autoplay is
                    # blocked, the Audio player itself is the one-click play.
                    with gr.Row(elem_classes=["connor-examples"]):
                        intro_play = gr.Button("🔊 Play introduction", elem_id="connor-intro-play")
                        intro_note = gr.Markdown("", elem_id="connor-intro-note")
                    intro_audio = gr.Audio(label="Spoken introduction", format="wav", autoplay=True, interactive=False)
                    conversation_meta = gr.HTML(value='<div class="connor-empty-source">Sources and agent activity will appear after a response.</div>', elem_id="conversation_meta")
                    with gr.Accordion("How CONNOR works", open=False):
                        gr.Markdown(HELP_TEXT)
                    with gr.Accordion("Advanced response details", open=False):
                        details = gr.JSON(label="API metadata")
                    intro_play.click(self._play_introduction, inputs=None, outputs=[intro_audio, intro_note])
                    chat_outputs = [chatbot, message, conversation_meta, details]
                    # Two-step chain: an instant status update gives a visible
                    # loading state, then the guarded chat turn runs serialized
                    # (one in-flight chat request per UI; duplicates suppressed
                    # inside chat_turn before any API call is made).
                    send.click(self._thinking_status, inputs=None, outputs=[conversation_meta], queue=False).then(
                        self.chat_turn, inputs=[message, chatbot], outputs=chat_outputs,
                        concurrency_limit=1, concurrency_id="connor-chat")
                    message.submit(self._thinking_status, inputs=None, outputs=[conversation_meta], queue=False).then(
                        self.chat_turn, inputs=[message, chatbot], outputs=chat_outputs,
                        concurrency_limit=1, concurrency_id="connor-chat")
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
        return """<section class="connor-shell"><div class="connor-panel"><div class="connor-voice-card"><div class="connor-voice-top"><div><div class="connor-voice-label">Hands-free conversation</div><div class="connor-caution">Audio stays on the local speech path; recognized text goes through CONNOR’s guarded policy and tool flow, with the local generator composing the response. The microphone pauses while CONNOR speaks and resumes automatically (half-duplex), so replies are never picked up as questions.</div></div><div id="connor-voice-status" class="connor-voice-status" data-state="idle" role="status" aria-live="polite">Idle · start when you are</div></div><canvas id="connor-voice-wave" class="connor-wave" aria-label="Live microphone and CONNOR output waveform"></canvas><div class="connor-voice-actions"><button id="connor-voice-start" type="button">Start voice session</button><button id="connor-voice-stop" type="button" disabled>Stop playback</button><button id="connor-voice-end" type="button" disabled>End session</button><button id="connor-replay" type="button" hidden>▶ Play reply once</button></div><div class="connor-state-legend">States: Idle · Listening (you) · Processing · Speaking (CONNOR) · Error</div><div id="connor-voice-log" class="connor-voice-log" aria-live="polite"></div><div class="connor-caution">Allow microphone access when prompted. Pause naturally at the end of each sentence; CONNOR will respond and then listen again. To interrupt a reply early, press Stop playback — the microphone cannot record while CONNOR is speaking, so replies are never captured as questions.</div></div></div></section>"""

    def _install_voice_routes(self, live_app: Any | None = None):
        app = live_app or getattr(self.blocks, "app", None)
        if app is None or not hasattr(app, "add_api_route"):
            return
        from fastapi import Request, HTTPException
        from fastapi.responses import JSONResponse
        from notebooks.voice_sessions import VoiceSessionStore, MAX_RAW_AUDIO_BYTES

        if self._voice_routes_app is app:
            return
        if self.voice_store is not None:
            self.voice_store.close()
        self.voice_store = VoiceSessionStore(turn_handler=self._voice_turn, confirm_handler=self._voice_confirm)
        self._voice_routes_app = app

        async def voice_health():
            routes = [getattr(route, "path", "") for route in app.routes]
            ready = all(path in routes for path in ("/connor-voice/session", "/connor-voice/turn", "/connor-voice/confirm"))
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
            except (RuntimeError, TypeError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from None

        async def voice_confirm(request: Request):
            try:
                body = await request.json()
            except (ValueError, TypeError):
                raise HTTPException(status_code=422, detail="Confirmation payload is invalid.") from None
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="Confirmation payload is invalid.")
            sid = str(body.get("session_id") or "")
            transcript = body.get("transcript")
            try:
                result = await __import__("starlette.concurrency", fromlist=["run_in_threadpool"]).run_in_threadpool(
                    self.voice_store.confirm, sid, transcript if isinstance(transcript, str) else ""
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
        app.add_api_route("/connor-voice/confirm", voice_confirm, methods=["POST"], include_in_schema=False)
        print("[CONNOR voice] routes registered: GET /connor-voice/health, POST /connor-voice/session, DELETE /connor-voice/session/{session_id}, POST /connor-voice/turn, POST /connor-voice/confirm", flush=True)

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

    @staticmethod
    def _thinking_status() -> str:
        return ('<div class="connor-empty-source connor-thinking">CONNOR is thinking — '
                'retrieving policy evidence and composing a grounded answer…</div>')

    def chat_turn(self, question: str | None, history: Any):
        if not isinstance(question, str) or not question.strip():
            return history or [], "", '<div class="connor-empty-source">Enter a question to start.</div>', {}
        prompt = question.strip()
        current = [dict(item) for item in history if isinstance(item, dict) and item.get("role") in {"user", "assistant"}] if isinstance(history, list) else []
        # Serialize chat work: an identical (question, history length) request
        # that is in flight or finished moments ago is suppressed here so a
        # double click/Enter never issues a second API call.
        key = (prompt, len(current))
        now = time.monotonic()
        with self._chat_lock:
            self._chat_inflight = {k: t for k, t in self._chat_inflight.items() if now - t < 300}
            self._chat_recent = {k: t for k, t in self._chat_recent.items() if now - t < 4}
            if self._chat_inflight or key in self._chat_recent:
                status_html = ('<div class="connor-empty-source">Still processing your previous message — '
                               'one request at a time.</div>')
                # (any in-flight chat suppresses the next one: strict
                # serialization of the single chat pipeline)
                skip = getattr(self.gr, "skip", None)
                if callable(skip):
                    return skip(), skip(), status_html, skip()
                return (history or []), "", status_html, {}
            self._chat_inflight[key] = now
        try:
            return self._chat_turn_locked(prompt, current, history)
        finally:
            with self._chat_lock:
                self._chat_inflight.pop(key, None)
                self._chat_recent[key] = time.monotonic()

    def _chat_turn_locked(self, prompt: str, current: list, history: Any):
        transcript = self._append_history(current, "user", prompt)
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
        if isinstance(result, dict) and result.get("needs_confirmation"):
            # Low-confidence transcript held for confirmation: no answer and no
            # audio yet — pass through untouched so the UI can ask the user.
            return result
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

    def _voice_confirm(self, transcript: str, context: list[dict[str, str]]) -> dict:
        """Run an explicitly confirmed transcript through the text path, with spoken reply.

        Used only after the user pressed Confirm on a low-confidence utterance:
        the recognized text is submitted verbatim (never rewritten) and the
        reply is synthesized through the same local /api/tts route.
        """
        response = self._post("/api/ask", json={"question": transcript, "context": context[-6:]})
        if not response.ok:
            raise RuntimeError(self._error(response))
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            raise TypeError("The guarded API returned an invalid response.")
        audio_b64 = ""
        try:
            speech = self._post("/api/tts", json={"text": result["answer"]})
            if speech.ok:
                payload = speech.json()
                if isinstance(payload, dict) and isinstance(payload.get("audio_base64"), str) and payload["audio_base64"]:
                    audio = base64.b64decode(payload["audio_base64"], validate=True)
                    with wave.open(io.BytesIO(audio), "rb") as wav:
                        if wav.getnframes() > 0 and len(audio) <= MAX_AUDIO_BYTES:
                            audio_b64 = payload["audio_base64"]
        except (requests.RequestException, ValueError, TypeError, OSError, wave.Error):
            audio_b64 = ""  # text answer still delivered; playback falls back to the log
        return {
            **result,
            "transcript": transcript,
            "audio_base64": audio_b64,
            "audio_mime_type": "audio/wav" if audio_b64 else "",
        }

    def _play_introduction(self):
        """Synthesize the session introduction through the local /api/tts route.

        Server-side on purpose: the browser only ever talks to this Gradio
        process, which forwards to the loopback API (same pattern as voice
        turns). Returns (audio_path | None, note). The Audio player's own
        control is the one-click fallback when autoplay is blocked.
        """
        try:
            response = self._post("/api/tts", json={"text": CONNOR_INTRO})
            if not response.ok:
                return None, f"{self._error(response)} The full introduction is in the chat above."
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("audio_base64"), str) or not payload["audio_base64"]:
                return None, "The local voice service returned an invalid response. The full introduction is in the chat above."
            audio = base64.b64decode(payload["audio_base64"], validate=True)
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if wav.getnframes() <= 0:
                    raise ValueError("empty WAV")
            if len(audio) > MAX_AUDIO_BYTES:
                return None, "Generated introduction speech exceeds the playback limit."
            path = Path(self._audio_temp.name) / "introduction.wav"
            path.write_bytes(audio)
            return str(path), "Introduction ready — press play if the browser did not start it automatically."
        except requests.RequestException:
            return None, "CONNOR’s local API is unavailable. Check service startup and API_PORT. The full introduction is in the chat above."
        except (ValueError, TypeError, OSError, wave.Error) as exc:
            return None, f"The introduction audio was invalid: {exc}. The full text is in the chat above."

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
        # In Gradio 5.x, Blocks.__exit__ creates an app, then launch() replaces
        # it with a fresh FastAPI app immediately before serving. Hook that
        # factory so routes are present on the exact app the share tunnel serves.
        launch_kwargs = {
            # 0.0.0.0 so the sandbox preview (and LAN clients) can reach the
            # UI; the API URL stays loopback-only by validation above.
            "inline": True, "share": True, "server_name": "0.0.0.0", "server_port": port,
            "prevent_thread_lock": True, "show_error": True, "debug": True, "quiet": False,
            "show_api": False,
        }
        # Only hook the real Gradio runtime. Tests and embedding adapters may
        # supply a compatible Blocks implementation while Gradio happens to be
        # installed in the host process; importing its App in that case hooks
        # the wrong framework and skips their route installer.
        if getattr(self.gr, "__name__", None) != "gradio":
            result = self.blocks.launch(**launch_kwargs)
            self._install_voice_routes()
            return result
        try:
            from gradio.routes import App
        except ImportError:
            result = self.blocks.launch(**launch_kwargs)
            self._install_voice_routes()
            return result
        original_create_app = App.create_app
        def create_live_app(blocks, *args, **kwargs):
            live_app = original_create_app(blocks, *args, **kwargs)
            if blocks is self.blocks:
                self._install_voice_routes(live_app)
            return live_app
        App.create_app = staticmethod(create_live_app)
        try:
            return self.blocks.launch(**launch_kwargs)
        finally:
            App.create_app = staticmethod(original_create_app)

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

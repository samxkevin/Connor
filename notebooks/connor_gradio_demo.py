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

# One intro message per new session: shown as the first assistant message,
# spoken at voice-session start, and playable from the Text conversation tab.
# Kept identical to CONNOR_INTRO in app.agent.workflow so a typed "Hello" and
# the session greeting read the same words.
CONNOR_INTRO = (
    "Hello, I am Connor. C.O.N.N.O.R. stands for Conversational Operations Navigator "
    "for Needs, Onboarding and Resolution. I am here to help you understand workplace "
    "policies, access your authorized employee services, and navigate IT support. "
    "You can speak naturally or type your questions. I will explain what I know, "
    "show you the sources behind policy answers, and let you know when I cannot verify something."
)

# Plain-language help behind the "How CONNOR works" accordion. Describes real
# runtime behavior: guarded RAG for policy, MCP for personal data, ticket
# actions, citations, refusals, and continuous voice states.
HELP_TEXT = (
    "**How CONNOR works**\n\n"
    "- **Policy questions**: Ask things like *How do I request annual leave?* CONNOR searches the "
    "official policy documents in this workspace and answers only from what they say.\n"
    "- **Personal questions**: *What is my remaining leave balance?* or *What IT assets are assigned to me?* "
    "are answered through the authorized employee service using the demo account configured for "
    "this session, never another employee's records.\n"
    "- **Tickets**: *Create a helpdesk ticket for ...* opens a real ticket through the ticket service "
    "and returns the ticket ID.\n"
    "- **Sources**: Every policy answer lists the document sections it used, right under the reply.\n"
    "- **Refusals**: If CONNOR declines, the reason is shown: the evidence did not support the "
    "answer (*Guardrail refusal*), the question was off-topic or out of scope, or it would touch "
    "restricted data. Refusals are protective, not failures.\n"
    "- **Labels**: *rag* means policy search, *mcp* means the authorized employee service, "
    "*Guardrail refusal* means a safeguard withheld the answer, and *response approved* means the "
    "answer passed grounding and authorization checks. The raw values stay visible for diagnostics.\n"
    "- **Voice states**: *Idle* (ready), *Listening* (your microphone is live), *Processing* (CONNOR is "
    "thinking), *Speaking* (Connor is replying), *Error* (a recoverable notice or "
    "actionable error). While Connor speaks you can talk over the reply to interrupt it (barge-in): "
    "playback stops and your new question is processed right away. An echo gate keeps Connor's own "
    "voice from being taken as your words. If a recording cannot be understood, CONNOR keeps your "
    "session open and resumes listening automatically. Use **Stop playback** to stop a reply without "
    "ending the session."
)

# Friendly activity labels (raw technical value preserved in parentheses).
# JavaScript mirrors this map in APP_JS; keep both in sync.
ACTIVITY_LABELS = {
    "mcp": "Authorized employee service (mcp)",
    "rag": "Policy search (rag)",
    "ticket": "Helpdesk ticket action (ticket)",
    "conversational": "Direct conversation reply (conversational)",
    "concern": "Workplace concern guidance (concern)",
    "validation": "Input validation (validation)",
    "safety": "Safety safeguard (safety)",
    "scope": "Topic scope (scope)",
    "authorization": "Employee authorization (authorization)",
    "confirmation": "Transcript confirmation (confirmation)",
    "error": "Request error (error)",
    "unavailable": "API unavailable (unavailable)",
    "unknown": "Unclassified (unknown)",
}

HEAD_HTML = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
    'family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap">'
)
CSS = r"""
/* Font families loaded via <link> in head (avoiding adoptedStyleSheets @import warnings): Roboto+Serif, Roboto+Mono */
:root, html[data-connor-theme="light"] {
  color-scheme: light;
  --bg: #f6f5f2;
  --surface: rgba(255, 255, 255, 0.96);
  --surface-solid: #ffffff;
  --surface-2: #efede8;
  --ink: #141715;
  --muted: #58605c;
  --line: #d6d3cb;
  --accent: #0f766e;
  --accent-soft: rgba(15, 118, 110, 0.11);
  --accent-2: #ea580c;
  --accent-2-soft: rgba(234, 88, 12, 0.11);
  --user: #e7f0ee;
  --shadow: 0 22px 60px rgba(20, 23, 21, 0.08);
  --danger: #b91c1c;
  --danger-soft: rgba(185, 28, 28, 0.09);
  --good: #0f766e;
  --speak: #c2410c;
  --notice: #b45309;
  --notice-soft: rgba(180, 83, 9, 0.10);
  --btn-ink: #f8faf9;
  --color-accent: var(--accent);
  --color-accent-soft: var(--accent-soft);
  --button-primary-background-fill: var(--accent);
  --button-primary-background-fill-hover: #0d625b;
  --button-primary-border-color: var(--accent);
  --button-primary-text-color: var(--btn-ink);
  --body-background-fill: var(--bg);
  --background-fill-primary: var(--surface-solid);
  --background-fill-secondary: var(--surface-2);
  --block-background-fill: var(--surface-solid);
  --block-label-background-fill: var(--surface-2);
  --block-label-text-color: var(--muted);
  --block-title-text-color: var(--muted);
  --block-border-color: var(--line);
  --body-text-color: var(--ink);
  --body-text-color-subdued: var(--muted);
  --border-color-primary: var(--line);
  --border-color-accent: var(--accent);
  --panel-background-fill: var(--surface);
  --input-background-fill: var(--surface-solid);
  --input-border-color: var(--line);
  --input-placeholder-color: var(--muted);
  --button-secondary-background-fill: var(--surface-2);
  --button-secondary-background-fill-hover: #e5e2da;
  --button-secondary-border-color: var(--line);
  --button-secondary-text-color: var(--ink);
  --chatbot-body-text-color: var(--ink);
  --chatbot-code-background-color: var(--surface-2);
}
html[data-connor-theme="dark"] {
  color-scheme: dark;
  --bg:#000000;
  --surface: rgba(14, 16, 15, 0.94);
  --surface-solid: #0f1211;
  --surface-2: #161a18;
  --ink: #f2f4f0;
  --muted: #a3aba6;
  --line: #282f2b;
  --accent: #5ec9a9;
  --accent-soft: rgba(94, 201, 169, 0.14);
  --accent-2: #f97316;
  --accent-2-soft: rgba(249, 115, 22, 0.15);
  --user: #14221e;
  --shadow: 0 28px 80px rgba(0, 0, 0, 0.62);
  --danger: #f87171;
  --danger-soft: rgba(248, 113, 113, 0.12);
  --good: #6ee7b7;
  --speak: #fb923c;
  --notice: #fbbf24;
  --notice-soft: rgba(251, 191, 36, 0.11);
  --btn-ink: #07100d;
  --color-accent: var(--accent);
  --color-accent-soft: var(--accent-soft);
  --button-primary-background-fill: var(--accent);
  --button-primary-background-fill-hover: #7ad6ba;
  --button-primary-border-color: var(--accent);
  --button-primary-text-color: var(--btn-ink);
  --body-background-fill: var(--bg);
  --background-fill-primary: var(--surface-solid);
  --background-fill-secondary: var(--surface-2);
  --block-background-fill: var(--surface-solid);
  --block-label-background-fill: var(--surface-2);
  --block-label-text-color: var(--muted);
  --block-title-text-color: var(--muted);
  --block-border-color: var(--line);
  --body-text-color: var(--ink);
  --body-text-color-subdued: var(--muted);
  --border-color-primary: var(--line);
  --border-color-accent: var(--accent);
  --panel-background-fill: var(--surface);
  --input-background-fill: var(--surface-solid);
  --input-border-color: var(--line);
  --input-placeholder-color: var(--muted);
  --button-secondary-background-fill: var(--surface-2);
  --button-secondary-background-fill-hover: #1e2421;
  --button-secondary-border-color: var(--line);
  --button-secondary-text-color: var(--ink);
  --chatbot-body-text-color: var(--ink);
  --chatbot-code-background-color: var(--surface-2);
}
/* Third theme: Metallic. Absolute-black canvas, graphite and gunmetal
   surfaces, chrome-silver accents and white/grey ink. Dark-leaning, so the
   Gradio dark class stays engaged (see applyTheme in APP_JS). */
html[data-connor-theme="metallic"] {
  color-scheme: dark;
  --bg:#000000;
  --surface: rgba(27, 29, 32, 0.96);
  --surface-solid: #1b1d20;
  --surface-2: #24272b;
  --ink: #f4f5f7;
  --muted: #a9aeb6;
  --line: #3b4047;
  --accent: #c9ced6;
  --accent-soft: rgba(201, 206, 214, 0.13);
  --accent-2: #8f96a1;
  --accent-2-soft: rgba(143, 150, 161, 0.14);
  --user: #23262a;
  --shadow: 0 28px 80px rgba(0, 0, 0, 0.72);
  --danger: #e08b8b;
  --danger-soft: rgba(224, 139, 139, 0.12);
  --good: #8fc7ad;
  --speak: #dfe3e8;
  --notice: #d8bd7a;
  --notice-soft: rgba(216, 189, 122, 0.11);
  --btn-ink: #0b0c0e;
  --color-accent: var(--accent);
  --color-accent-soft: var(--accent-soft);
  --button-primary-background-fill: var(--accent);
  --button-primary-background-fill-hover: #e3e7ec;
  --button-primary-border-color: var(--accent);
  --button-primary-text-color: var(--btn-ink);
  --body-background-fill: var(--bg);
  --background-fill-primary: var(--surface-solid);
  --background-fill-secondary: var(--surface-2);
  --block-background-fill: var(--surface-solid);
  --block-label-background-fill: var(--surface-2);
  --block-label-text-color: var(--muted);
  --block-title-text-color: var(--muted);
  --block-border-color: var(--line);
  --body-text-color: var(--ink);
  --body-text-color-subdued: var(--muted);
  --border-color-primary: var(--line);
  --border-color-accent: var(--accent);
  --panel-background-fill: var(--surface);
  --input-background-fill: var(--surface-solid);
  --input-border-color: var(--line);
  --input-placeholder-color: var(--muted);
  --button-secondary-background-fill: var(--surface-2);
  --button-secondary-background-fill-hover: #2e3237;
  --button-secondary-border-color: var(--line);
  --button-secondary-text-color: var(--ink);
  --chatbot-body-text-color: var(--ink);
  --chatbot-code-background-color: var(--surface-2);
}

html, body {
  min-height: 100%;
  background: var(--bg) !important;
  color: var(--ink) !important;
}
body {
  margin: 0;
  font-family: 'Inter', Georgia, serif !important;
}
#connor-glow {
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  background:
    radial-gradient(640px circle at var(--pointer-x, 50%) var(--pointer-y, 30%), var(--accent-soft), transparent 72%),
    radial-gradient(520px circle at 88% 8%, var(--accent-2-soft), transparent 64%);
}
#connor-atmosphere {
  position: fixed;
  inset: 0;
  z-index: 0;
  width: 100vw;
  height: 100vh;
  pointer-events: none;
  opacity: 0.34;
}
.connor-thinking {
  color: var(--accent-2);
  animation: connor-pulse 1.2s ease-in-out infinite;
}
@keyframes connor-pulse {
  0%, 100% { opacity: 0.55; }
  50% { opacity: 1; }
}
.gradio-container {
  position: relative;
  z-index: 1;
  width: 100% !important;
  max-width: 1360px !important;
  margin: 0 auto !important;
  padding: clamp(14px, 2.4vw, 32px) !important;
  overflow-x: hidden !important;
  background: transparent !important;
  color: var(--ink) !important;
  font-family: 'Inter', Georgia, serif !important;
  --color-accent: var(--accent);
  --color-accent-soft: var(--accent-soft);
  --button-primary-background-fill:var(--accent);
  --button-primary-background-fill-hover: var(--accent);
  --button-primary-border-color: var(--accent);
  --button-primary-text-color: var(--btn-ink);
}
.gradio-container * {
  box-sizing: border-box;
}
.gradio-container > .main,
.gradio-container .main,
.gradio-container .wrap,
.gradio-container .tabs,
.gradio-container .tabitem {
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  background: transparent !important;
}
footer, .built-with, .built-with-gradio, [class*="built-with"],
#settings, [aria-label="Settings"], button[title="Settings"] {
  display: none !important;
}

/* Remove Gradio 5 duplicate visually-hidden tab measurement bar so tab labels appear once */
.tab-wrapper > .tab-container.visually-hidden,
.tab-wrapper > .overflow-menu {
  display: none !important;
}
.tab-wrapper {
  height: auto !important;
  min-height: 0 !important;
  overflow: visible !important;
  position: relative !important;
  z-index: 2 !important;
  border-bottom: 1px solid var(--line) !important;
  margin-bottom: 16px !important;
  padding-bottom: 0 !important;
  background: transparent !important;
}
.tab-wrapper > .tab-container[role="tablist"] {
  display: flex !important;
  flex-wrap: wrap !important;
  height: auto !important;
  min-height: 0 !important;
  gap: 6px !important;
  overflow: visible !important;
  border: 0 !important;
  background: transparent !important;
}
.gradio-container button[role="tab"] {
  border: 0 !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  background: transparent !important;
  color: var(--muted) !important;
  padding: 12px 18px !important;
  font: 500 13px 'IBM Plex Mono', monospace !important;
  letter-spacing: 0.04em !important;
  cursor: pointer;
  transition: color 0.15s ease, border-color 0.15s ease;
}
.gradio-container button[role="tab"]:hover {
  color: var(--ink) !important;
}
.gradio-container [role="tab"][aria-selected="true"],
.gradio-container button[role="tab"][aria-selected="true"] {
  color: var(--ink) !important;
  border-bottom-color: var(--accent-2) !important;
  box-shadow: inset 0 -2px var(--accent-2) !important;
}

/* Header & Brand Hero */
.connor-shell {
  width: 100%;
  max-width: 1360px;
  margin: 0 auto;
}
.connor-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 6px 0 18px;
  border-bottom: 1px solid var(--line);
}
.connor-brand {
  display: flex;
  align-items: center;
  gap: 12px;
}
.connor-mark {
  width: 40px;
  height: 40px;
  display: grid;
  place-items: center;
  border: 1px solid var(--accent-2);
  border-radius: 8px;
  color: var(--accent-2);
  background: var(--accent-2-soft);
  font: 600 18px 'IBM Plex Mono', monospace;
}
.connor-brand-meta {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.connor-name {
  font: 600 14px 'IBM Plex Mono', monospace;
  letter-spacing: 0.18em;
  color: var(--ink);
}
.connor-sub {
  font: 400 10.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.1em;
  color: var(--muted);
  text-transform: uppercase;
}
.connor-nav-right {
  display: flex;
  align-items: center;
  gap: 12px;
}
.connor-mode-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 11px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface);
  color: var(--muted);
  font: 500 10.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.connor-mode-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
}
#connor-theme-toggle {
  position: fixed;
  z-index: 90;
  top: 16px;
  right: 18px;
  width: 38px;
  height: 38px;
  padding: 0;
  display: grid;
  place-items: center;
  border: 1px solid var(--line);
  border-radius: 50%;
  background: var(--surface);
  color: var(--ink);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.14);
  font: 500 16px 'IBM Plex Mono', monospace;
  cursor: pointer;
}
#connor-theme-toggle:hover {
  border-color: var(--accent-2);
  color: var(--accent-2);
}

.connor-intro {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.9fr);
  align-items: stretch;
  gap: clamp(20px, 4vw, 48px);
  padding: clamp(22px, 3vw, 38px) 0 22px;
}
.connor-intro-copy {
  min-width: 0;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.connor-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--accent);
  font: 600 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}
.connor-eyebrow-sep {
  color: var(--accent-2);
  font-weight: 600;
}
.connor-wordmark {
  margin: 10px 0 0;
  color: var(--ink);
  font: 400 clamp(38px, 5.4vw, 68px)/1.02 'Inter', Georgia, serif;
  letter-spacing: 0.04em;
}
.connor-wordmark .dot {
  color: var(--accent-2);
}
.connor-acronym {
  margin: 10px 0 0;
  max-width: 760px;
  color: var(--ink);
  font: 500 clamp(16px, 1.85vw, 22px)/1.35 'Inter', Georgia, serif;
  letter-spacing: -0.01em;
}
.connor-tagline {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 14px 0 0;
  color: var(--muted);
  font: 400 14.5px/1.55 'Inter', Georgia, serif;
}
.connor-tagline:before {
  content: "";
  width: 28px;
  height: 2px;
  flex: none;
  background: var(--accent-2);
}
.connor-intro-aside {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 12px;
  padding: 18px 20px;
  border: 1px solid var(--line);
  border-top: 3px solid var(--accent-2);
  border-radius: 10px;
  background: var(--surface);
  box-shadow: var(--shadow);
}
.connor-pillar {
  display: grid;
  grid-template-columns: 74px minmax(0, 1fr);
  gap: 10px;
  align-items: baseline;
}
.connor-pillar-name {
  font: 600 11px 'IBM Plex Mono', monospace;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--accent);
}
.connor-pillar-desc {
  font: 400 13px/1.5 'Inter', Georgia, serif;
  color: var(--muted);
}

/* Panels & Chat */
.connor-panel {
  width: 100%;
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  background: var(--surface) !important;
  box-shadow: var(--shadow) !important;
  padding: clamp(16px, 2.2vw, 28px) !important;
}
.connor-chat-panel {
  gap: 14px !important;
}
.connor-chatbot {
  min-height: 440px;
  border: 0 !important;
  background: transparent !important;
}
.connor-chatbot > div,
.connor-chatbot .bubble-wrap,
.connor-chatbot .wrapper {
  background: var(--surface-solid) !important;
  color: var(--ink) !important;
  border-color: var(--line) !important;
  border-radius: 10px !important;
}
.connor-chatbot [data-testid="bot"],
.connor-chatbot .message.bot {
  border: 1px solid var(--line) !important;
  border-left: 3px solid var(--accent) !important;
  border-radius: 10px !important;
  background: var(--surface-2) !important;
  color: var(--ink) !important;
  padding: 14px 18px !important;
  font: 400 15px/1.7 'Inter', Georgia, serif !important;
  max-width: min(92%, 820px) !important;
}
.connor-chatbot [data-testid="user"],
.connor-chatbot .message.user {
  border: 1px solid var(--line) !important;
  border-right: 3px solid var(--accent-2) !important;
  border-radius: 10px !important;
  background: var(--user) !important;
  color: var(--ink) !important;
  padding: 14px 18px !important;
  font: 400 15px/1.7 'Inter', Georgia, serif !important;
  max-width: min(86%, 720px) !important;
}
/* User bubbles live in a right-aligned, shrink-wrapped row. The percentage
   max-width above resolves against that same shrink-wrapped box, so a short
   first message collapses to padding-only width (content box ~3px) and the
   chatbot's word-break then splits it letter by letter ("Hi" -> "H" over "i").
   Size the bubble to its content with an absolute cap instead: short messages
   hug their text on one line, long messages still wrap at 720px. Must follow
   the rule above so it wins the cascade at equal specificity. */
.connor-chatbot [data-testid="user"],
.connor-chatbot .message.user {
  width: max-content !important;
  max-width: 720px !important;
}
.connor-chatbot .message p,
.connor-chatbot .message li,
.connor-chatbot .message span,
.connor-chatbot .prose,
.connor-chatbot .prose * {
  color: var(--ink) !important;
}
.connor-chatbot .icon-button,
.connor-chatbot button.icon-button {
  background: var(--surface-2) !important;
  color: var(--muted) !important;
  border: 1px solid var(--line) !important;
}

.connor-compose-row {
  align-items: stretch !important;
  gap: 12px !important;
}
.connor-compose-row > * {
  min-width: 0;
}
.connor-composer,
.connor-composer .wrap,
.connor-composer label {
  background: transparent !important;
  border: 0 !important;
  padding: 0 !important;
}
.connor-composer label span {
  color: var(--muted) !important;
  font: 500 11px 'IBM Plex Mono', monospace !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  margin-bottom: 6px !important;
}
.connor-composer textarea,
.connor-composer input {
  min-height: 62px !important;
  padding: 14px 16px !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  background: var(--surface-solid) !important;
  color: var(--ink) !important;
  font: 400 15px/1.5 'Inter', Georgia, serif !important;
}
.connor-composer textarea:focus,
.connor-composer input:focus {
  border-color: var(--accent-2) !important;
  outline: none !important;
  box-shadow: 0 0 0 2px var(--accent-2-soft) !important;
}
.connor-primary,
.connor-primary button,
button.connor-primary,
.gradio-container button.primary {
  min-height:60px !important;
  border: 1px solid var(--accent) !important;
  border-radius: 8px !important;
  background: var(--accent) !important;
  color: var(--btn-ink) !important;
  box-shadow: none !important;
  font: 600 12px 'IBM Plex Mono', monospace !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  cursor: pointer;
}
.connor-primary:hover,
.connor-primary button:hover,
button.connor-primary:hover,
.gradio-container button.primary:hover {
  border-color: var(--accent-2) !important;
  box-shadow: 0 0 0 2px var(--accent-2-soft) !important;
}
.gradio-container button:not(.primary):not([role="tab"]) {
  color: var(--ink);
  border-color: var(--line);
}

/* Suggested questions & Intro Audio Deck */
.connor-examples {
  color: var(--muted) !important;
  font: 400 12px/1.6 'IBM Plex Mono', monospace !important;
  gap: 8px !important;
  align-items: center !important;
  flex-wrap: wrap !important;
}
.connor-examples p,
.connor-examples strong {
  color: var(--muted) !important;
}
.connor-examples strong {
  color: var(--ink) !important;
  font-weight: 500 !important;
}
.connor-intro-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--accent-2);
  border-radius: 8px;
  background: var(--surface-2);
}
#connor-intro-play {
  min-height: 42px !important;
  padding: 10px 18px !important;
  border: 1px solid var(--accent-2) !important;
  border-radius: 7px !important;
  background: var(--surface-solid) !important;
  color: var(--ink) !important;
  font: 600 11.5px 'IBM Plex Mono', monospace !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  cursor: pointer;
  flex: 0 0 auto !important;
  width: auto !important;
}
#connor-intro-play:hover {
  background: var(--accent-2-soft) !important;
}
#connor-intro-play:disabled {
  opacity: 0.6;
  cursor: wait;
}
#connor-intro-note {
  margin: 0 !important;
  min-width: 180px;
  flex: 1 1 220px;
  color: var(--muted) !important;
  font: 400 12px/1.5 'IBM Plex Mono', monospace !important;
}
#connor-intro-note p {
  margin: 0 !important;
  color: var(--muted) !important;
}
#connor-intro-player-wrap {
  width: 100%;
  margin-top: 8px;
}
#connor-intro-player {
  width: 100%;
  height: 40px;
  display: block;
}
/* Keep Gradio's fallback audio element compact and hidden until it holds a file */
#connor-intro-audio {
  display: none !important;
}
#connor-intro-audio.connor-has-audio {
  display: block !important;
}

/* Sources & activity */
.connor-section-title {
  margin: 2px 0 10px;
  color: var(--ink);
  font: 500 15px 'Inter', Georgia, serif;
}
.connor-source-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
}
.connor-source-card {
  border: 1px solid var(--line);
  border-left: 3px solid var(--accent);
  border-radius: 8px;
  background: var(--surface-2);
  padding: 12px 14px;
}
.connor-source-title {
  color: var(--ink);
  font: 500 14px 'Inter', Georgia, serif;
}
.connor-source-meta,
.connor-tools,
.connor-empty-source {
  margin-top: 6px;
  color: var(--muted);
  font: 400 11.5px/1.65 'IBM Plex Mono', monospace;
  overflow-wrap: anywhere;
}
.connor-pill {
  display: inline-flex;
  align-items: center;
  margin: 0 6px 6px 0;
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 4px 10px;
  background: var(--surface-2);
  color: var(--accent);
  font: 500 10.5px/1.4 'IBM Plex Mono', monospace;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}
.connor-pill-warn {
  border-color: var(--accent-2);
  background: var(--accent-2-soft);
  color: var(--speak);
}

/* Accordions, JSON, Upload tab - consistent in both light and dark modes */
.gradio-container .accordion,
.gradio-container .block,
.gradio-container .form {
  background: var(--surface-solid) !important;
  border-color: var(--line) !important;
  color: var(--ink) !important;
  border-radius: 8px !important;
}
.gradio-container .accordion .label-wrap,
.gradio-container .accordion button.label-wrap {
  background: var(--surface-2) !important;
  color: var(--ink) !important;
  padding: 12px 14px !important;
  font: 500 13px 'IBM Plex Mono', monospace !important;
}
.gradio-container .accordion .prose,
.gradio-container .accordion .prose *,
.gradio-container .markdown,
.gradio-container .markdown * {
  color: var(--ink);
}
.gradio-container input,
.gradio-container textarea {
  background: var(--surface-solid) !important;
  color: var(--ink) !important;
  border-color: var(--line) !important;
}
.gradio-container .audio-container,
.gradio-container [data-testid="waveform-controls"] {
  background: var(--surface-2) !important;
  color: var(--ink) !important;
}

/* Continuous Voice Deck */
.connor-voice-card {
  width: 100%;
  margin: 0 auto;
  padding: clamp(18px, 3vw, 34px);
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface-2);
}
.connor-voice-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 20px;
}
.connor-voice-label {
  color: var(--ink);
  font: 500 clamp(22px, 2.8vw, 32px)/1.15 'Inter', Georgia, serif;
}
.connor-voice-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  max-width: 52%;
  padding: 8px 14px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface-solid);
  color: var(--muted);
  font: 500 12px/1.4 'IBM Plex Mono', monospace;
  text-align: left;
  overflow-wrap: anywhere;
}
.connor-voice-status:before {
  content: "";
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex: none;
  background: var(--muted);
}
.connor-voice-status[data-state="listening"],
.connor-voice-status[data-state="speech"] {
  color: var(--good);
  border-color: var(--good);
  background: var(--accent-soft);
}
.connor-voice-status[data-state="listening"]:before,
.connor-voice-status[data-state="speech"]:before {
  background: var(--good);
}
.connor-voice-status[data-state="speaking"] {
  color: var(--speak);
  border-color: var(--accent-2);
  background: var(--accent-2-soft);
}
.connor-voice-status[data-state="speaking"]:before {
  background: var(--accent-2);
  animation: connor-pulse 0.9s ease-in-out infinite;
}
.connor-voice-status[data-state="processing"],
.connor-voice-status[data-state="connecting"],
.connor-voice-status[data-state="requesting"],
.connor-voice-status[data-state="calibrating"],
.connor-voice-status[data-state="confirming"] {
  color: var(--accent-2);
  border-color: var(--accent-2);
  animation: connor-pulse 1.2s ease-in-out infinite;
}
.connor-voice-status[data-state="processing"]:before,
.connor-voice-status[data-state="connecting"]:before,
.connor-voice-status[data-state="requesting"]:before,
.connor-voice-status[data-state="calibrating"]:before,
.connor-voice-status[data-state="confirming"]:before {
  background: var(--accent-2);
}
.connor-voice-status[data-state="notice"] {
  color: var(--notice);
  border-color: var(--notice);
  background: var(--notice-soft);
}
.connor-voice-status[data-state="notice"]:before {
  background: var(--notice);
}
.connor-voice-status[data-state="error"] {
  color: var(--danger);
  border-color: var(--danger);
  background: var(--danger-soft);
}
.connor-voice-status[data-state="error"]:before {
  background: var(--danger);
}
.connor-wave {
  width: 100%;
  height: 132px;
  display: block;
  margin: 22px 0;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: var(--surface-solid);
}
.connor-voice-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-start;
  gap: 10px;
}
.connor-voice-actions button {
  min-width: 164px;
  min-height: 46px;
  padding: 11px 18px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface-solid);
  color: var(--ink);
  font: 600 11.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  cursor: pointer;
}
.connor-voice-actions #connor-voice-start {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--btn-ink);
}
.connor-voice-actions #connor-voice-start:hover:not(:disabled) {
  border-color: var(--accent-2);
  box-shadow: 0 0 0 2px var(--accent-2-soft);
}
.connor-voice-actions #connor-voice-stop:not(:disabled) {
  border-color: var(--accent-2);
  color: var(--speak);
  background: var(--accent-2-soft);
}
.connor-voice-actions #connor-voice-end {
  background: var(--surface-solid);
}
.connor-voice-actions button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
#connor-replay {
  border-color: var(--accent-2);
  background: var(--accent-2-soft);
  color: var(--speak);
}
.connor-state-legend {
  margin-top: 12px;
  color: var(--muted);
  font: 400 10.5px/1.6 'IBM Plex Mono', monospace;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.connor-voice-log {
  margin-top: 20px;
  max-height: 380px;
  overflow: auto;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.connor-voice-line {
  padding: 12px 15px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--line);
  border-radius: 8px;
  background: var(--surface-solid);
  color: var(--ink);
  font: 400 14px/1.6 'Inter', Georgia, serif;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.connor-voice-line[data-who="you"] {
  border-left-color: var(--accent);
}
.connor-voice-line[data-who="assistant"] {
  border-left-color: var(--accent-2);
}
.connor-voice-line[data-who="notice"] {
  border-left-color: var(--notice);
  background: var(--notice-soft);
}
.connor-voice-line[data-who="error"] {
  border-left-color: var(--danger);
  background: var(--danger-soft);
}
.connor-voice-line small {
  display: block;
  margin-bottom: 5px;
  color: var(--accent);
  font: 600 10px 'IBM Plex Mono', monospace;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.connor-voice-line[data-who="assistant"] small {
  color: var(--speak);
}
.connor-voice-line[data-who="notice"] small {
  color: var(--notice);
}
.connor-voice-line[data-who="error"] small {
  color: var(--danger);
}
.connor-confirm-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 10px;
}
.connor-confirm-actions button {
  min-height: 36px;
  padding: 8px 14px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--surface-2);
  color: var(--ink);
  font: 600 10.5px 'IBM Plex Mono', monospace;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  cursor: pointer;
}
.connor-confirm-actions button:first-child {
  border-color: var(--accent);
  background: var(--accent);
  color: var(--btn-ink);
}
.connor-caution {
  max-width: 820px;
  margin-top: 12px;
  color: var(--muted);
  font: 400 11.5px/1.7 'IBM Plex Mono', monospace;
}

@media (max-width: 860px) {
  .connor-intro {
    grid-template-columns: 1fr;
    gap: 18px;
    padding: 20px 0 18px;
  }
}
@media (max-width: 760px) {
  .gradio-container { padding: 12px !important; }
  .connor-nav { padding: 8px 46px 14px 0; flex-wrap: wrap; }
  .connor-wordmark { font-size: clamp(32px, 11vw, 48px); }
  .connor-acronym { font-size: 16px; }
  .connor-panel, .connor-chat-panel { padding: 14px !important; }
  .connor-chatbot [data-testid="bot"],
  .connor-chatbot .message.bot,
  .connor-chatbot [data-testid="user"],
  .connor-chatbot .message.user {
    max-width: 100% !important;
    padding: 12px 14px !important;
  }
  .connor-compose-row { display: flex !important; flex-direction: column !important; }
  .connor-compose-row button { width: 100% !important; }
  .connor-intro-bar { flex-direction: column; align-items: stretch; }
  #connor-intro-play { width: 100% !important; }
  #connor-intro-note { flex: none; min-width: 0; width: 100%; }
  .connor-voice-top { flex-direction: column; }
  .connor-voice-status { max-width: 100%; }
  .connor-voice-actions button { flex: 1 1 100%; }
  .connor-wave { height: 100px; }
  .gradio-container button[role="tab"] { padding: 10px 12px !important; font-size: 12px !important; }
  #connor-theme-toggle { top: 12px; right: 12px; width: 34px; height: 34px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after {
    scroll-behavior: auto !important;
    animation: none !important;
    transition: none !important;
  }
}
/* --- Visual refinement: calm, product-led workplace interface --- */
:root, html[data-connor-theme="light"] {
  --bg: #f5f7f5; --surface: rgba(255,255,255,.98); --surface-solid: #fff;
  --surface-2: #f7f9f7; --ink: #1d2923; --muted: #63736a; --line: #e0e7e2;
  --accent: #216b55; --accent-soft: rgba(33,107,85,.09);
  --accent-2: #b87855; --accent-2-soft: rgba(184,120,85,.10);
  --user: #edf4ef; --shadow: 0 8px 24px rgba(25,43,33,.045); --btn-ink: #fff;
}
html[data-connor-theme="dark"] {
  --bg: #141a16; --surface: rgba(27,36,30,.98); --surface-solid: #1b241e;
  --surface-2: #202b24; --ink: #e8efe9; --muted: #a0afa5; --line: #344138;
  --accent: #83c7a6; --accent-soft: rgba(131,199,166,.11);
  --accent-2: #d3a184; --accent-2-soft: rgba(211,161,132,.12);
  --user: #25352b; --shadow: 0 12px 32px rgba(0,0,0,.22); --btn-ink: #102017;
}
html[data-connor-theme="metallic"] {
  --bg: #15191d; --surface: rgba(31,36,41,.98); --surface-solid: #20262b;
  --surface-2: #282f35; --ink: #eef1f3; --muted: #aab3ba; --line: #414a52;
  --accent: #b8c4cc; --accent-soft: rgba(184,196,204,.12);
  --accent-2: #98a7ae; --accent-2-soft: rgba(152,167,174,.12);
  --user: #2b3339; --shadow: 0 12px 32px rgba(0,0,0,.28); --btn-ink: #171c20;
}
html, body, input, textarea, button, select,
.gradio-container, .gradio-container * {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
#connor-glow, #connor-atmosphere { display: none !important; }
.gradio-container, .connor-shell { max-width: 1200px !important; }
.connor-nav { align-items: center; padding: 4px 0 15px; }
.connor-mark {
  width: 38px; height: 38px; border-color: var(--line); border-radius: 9px;
  background: var(--surface-2); color: var(--accent);
  font: 600 17px 'IBM Plex Mono', monospace;
}
.connor-name { font: 600 13px 'IBM Plex Mono', monospace; letter-spacing: .10em; }
.connor-sub { font: 500 10px 'IBM Plex Mono', monospace; letter-spacing: .07em; }
.connor-mode-pill {
  border-radius: 6px; padding: 6px 9px; background: transparent;
  font: 500 10px 'IBM Plex Mono', monospace; letter-spacing: .04em;
}
.connor-mode-dot { width: 6px; height: 6px; background: var(--accent-2); }
#connor-theme-toggle {
  position: static; width: 34px; height: 34px; border-radius: 8px;
  box-shadow: none; font: 500 15px 'IBM Plex Mono', monospace;
}
#connor-theme-toggle:hover { background: var(--surface-2); border-color: var(--line); color: var(--accent); }
.connor-intro {
  grid-template-columns: minmax(0,1.4fr) minmax(280px,.86fr);
  gap: clamp(24px,4vw,44px); padding: 30px 0 24px;
}
.connor-eyebrow { font: 600 10px 'IBM Plex Mono', monospace; letter-spacing: .12em; }
.connor-wordmark {
  margin-top: 12px; font: 600 clamp(34px,4.4vw,50px)/1.12 'Inter', sans-serif;
  letter-spacing: -.045em;
}
.connor-wordmark .dot { color: inherit; }
.connor-acronym {
  margin-top: 9px; color: var(--muted);
  font: 500 12px/1.6 'IBM Plex Mono', monospace; letter-spacing: 0;
}
.connor-tagline { margin-top: 13px; font: 400 14px/1.65 'Inter', sans-serif; }
.connor-tagline:before { display: none; }
.connor-intro-aside {
  justify-content: flex-start; gap: 13px; padding: 19px 20px;
  border-top: 1px solid var(--line); border-radius: 10px;
  background: var(--surface-solid); box-shadow: none;
}
.connor-aside-heading { margin-bottom: 2px; color: var(--ink); font: 600 13px/1.4 'Inter', sans-serif; }
.connor-pillar { grid-template-columns: minmax(112px,.75fr) minmax(0,1.6fr); gap: 12px; }
.connor-pillar-name { color: var(--accent); font: 600 10px 'IBM Plex Mono', monospace; letter-spacing: .045em; }
.connor-pillar-desc { color: var(--muted); font: 400 12px/1.55 'Inter', sans-serif; }
.connor-panel {
  border-radius: 11px !important; background: var(--surface-solid) !important;
  box-shadow: 0 1px 2px rgba(20,35,26,.025) !important;
  padding: clamp(16px,2vw,24px) !important;
}
.connor-chat-panel { gap: 12px !important; }
.connor-chatbot { min-height: 420px; font-family: 'Inter', sans-serif !important; }
.connor-chatbot > div, .connor-chatbot .bubble-wrap, .connor-chatbot .wrapper { border-radius: 10px !important; }
.connor-chatbot [data-testid="bot"], .connor-chatbot .message.bot {
  border: 1px solid var(--line) !important; border-left: 1px solid var(--line) !important;
  border-radius: 10px !important; background: var(--surface-2) !important;
  padding: 13px 16px !important; font: 400 14px/1.7 'Inter', sans-serif !important;
}
.connor-chatbot [data-testid="user"], .connor-chatbot .message.user {
  border: 1px solid var(--line) !important; border-right: 1px solid var(--line) !important;
  border-radius: 10px !important; background: var(--user) !important;
  padding: 13px 16px !important; font: 400 14px/1.7 'Inter', sans-serif !important;
}
.connor-composer label span { font: 600 10px 'IBM Plex Mono', monospace !important; letter-spacing: .06em !important; }
.connor-composer textarea, .connor-composer input {
  min-height: 54px !important; padding: 12px 14px !important;
  border-radius: 8px !important; font: 400 14px/1.5 'Inter', sans-serif !important;
}
.connor-composer textarea:focus, .connor-composer input:focus {
  border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--accent-soft) !important;
}
.connor-primary, .connor-primary button, button.connor-primary, .gradio-container button.primary {
  min-height: 50px !important; border-radius: 8px !important;
  border-color: var(--accent) !important; background: var(--accent) !important;
  font: 600 12px 'Inter', sans-serif !important; letter-spacing: .015em !important;
  text-transform: none !important;
}
.connor-primary:hover, .connor-primary button:hover, button.connor-primary:hover, .gradio-container button.primary:hover {
  border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--accent-soft) !important;
}
.connor-examples { font: 400 12px/1.6 'Inter', sans-serif !important; }
.connor-intro-bar { border-left: 1px solid var(--line); border-radius: 9px; background: var(--surface-2); }
#connor-intro-play {
  border-color: var(--line) !important; border-radius: 7px !important;
  font: 600 11px 'Inter', sans-serif !important; letter-spacing: .01em !important;
  text-transform: none !important;
}
#connor-intro-play:hover { border-color: var(--accent) !important; background: var(--accent-soft) !important; }
.connor-section-title { font: 600 13px 'Inter', sans-serif; }
.connor-source-card { border-left: 1px solid var(--line); border-radius: 8px; background: var(--surface-2); }
.connor-source-title { font: 500 13px 'Inter', sans-serif; }
.connor-source-meta, .connor-tools, .connor-empty-source { font: 400 11px/1.65 'IBM Plex Mono', monospace; }
.connor-pill { border-radius: 5px; padding: 4px 7px; font: 500 10px/1.4 'IBM Plex Mono', monospace; letter-spacing: .025em; }
.gradio-container .accordion .label-wrap, .gradio-container .accordion button.label-wrap { font: 500 12px 'Inter', sans-serif !important; }
.connor-voice-card { border-radius: 10px; background: var(--surface-solid); }
.connor-voice-label { font: 600 clamp(21px,2.6vw,29px)/1.2 'Inter', sans-serif; }
.connor-voice-status { border-radius: 7px; font: 500 11px/1.4 'IBM Plex Mono', monospace; }
.connor-voice-status[data-state="speaking"], .connor-voice-status[data-state="processing"],
.connor-voice-status[data-state="connecting"], .connor-voice-status[data-state="requesting"],
.connor-voice-status[data-state="calibrating"], .connor-voice-status[data-state="confirming"] { animation: none !important; }
.connor-thinking { color: var(--muted); animation: none !important; }
.connor-voice-actions button {
  border-radius: 7px; font: 600 11px 'Inter', sans-serif;
  letter-spacing: .01em; text-transform: none;
}
.connor-state-legend, .connor-caution { font: 400 11px/1.65 'Inter', sans-serif; }
.gradio-container button:focus-visible, #connor-theme-toggle:focus-visible,
.connor-voice-actions button:focus-visible { outline: 3px solid var(--accent-soft); outline-offset: 2px; }
@media (max-width: 860px) { .connor-intro { grid-template-columns: 1fr; gap: 18px; } }
@media (max-width: 760px) {
  .connor-nav { padding: 7px 0 13px; }
  .connor-intro { padding: 22px 0 18px; }
  .connor-wordmark { font-size: clamp(32px,8vw,42px); }
  .connor-intro-aside { padding: 16px; }
  .connor-pillar { grid-template-columns: minmax(100px,.8fr) minmax(0,1.5fr); }
  #connor-theme-toggle { position: static; width: 34px; height: 34px; }
}

"""

APP_JS = r"""() => {
  const root = document.documentElement, key = 'connor-theme-v3';
  const C = window.__connorVoice || (window.__connorVoice = {});
  const byId = (id) => document.getElementById(id);
  const reduceMotion = () => Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  // Ensure Google Fonts stylesheet exists (avoids @import warnings inside adoptedStyleSheets)
  if (!document.querySelector('link[data-connor-fonts]')) {
    const lk = document.createElement('link');
    lk.rel = 'stylesheet';
    lk.dataset.connorFonts = '1';
    lk.href = 'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap';
    document.head.appendChild(lk);
  }

  const THEME_ORDER = ['light', 'dark', 'metallic'];
  function syncThemeButton() {
    const b = byId('connor-theme-toggle');
    if (!b) return;
    const mode = root.dataset.connorTheme;
    // The toggle keeps its existing look: metallic reuses the dark glyph.
    const dark = mode === 'dark' || mode === 'metallic';
    const text = dark ? '◐' : '◑';
    // Tooltip names the next state in the light -> dark -> metallic -> light cycle.
    const next = mode === 'light' ? 'dark' : (mode === 'dark' ? 'metallic' : 'light');
    const title = 'Switch to ' + next + ' appearance';
    if (b.textContent !== text) b.textContent = text;
    if (b.title !== title) { b.title = title; b.setAttribute('aria-label', title); }
  }
  const applyTheme = (v) => {
    const mode = THEME_ORDER.indexOf(v) >= 0 ? v : 'dark';
    const prev = root.dataset.connorTheme;
    root.dataset.connorTheme = mode;
    // Keep Gradio's own dark class aligned so every built-in widget matches our
    // theme; Metallic is dark-leaning (absolute black canvas), so it engages it too.
    if (document.body) {
      document.body.classList.toggle('dark', mode !== 'light');
    }
    try { localStorage.setItem(key, mode); } catch (e) {}
    syncThemeButton();
    if (prev !== mode) scheduleDraw();
  };
  let savedTheme = '';
  try { savedTheme = localStorage.getItem(key) || ''; } catch (e) {}
  applyTheme(savedTheme || (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));

  /* ---- Atmospheric grid ---- */
  function ensureLayers() {
    if (!C.glow) {
      const g = document.createElement('div');
      g.id = 'connor-glow';
      g.setAttribute('aria-hidden', 'true');
      g.style.setProperty('--pointer-x', '50%');
      g.style.setProperty('--pointer-y', '30%');
      document.body.prepend(g);
      C.glow = g;
    }
    if (!C.ambientCanvas) {
      const c = document.createElement('canvas');
      c.id = 'connor-atmosphere';
      c.setAttribute('aria-hidden', 'true');
      document.body.prepend(c);
      C.ambientCanvas = c;
      C.ambientCtx = c.getContext('2d', { alpha: true });
    }
    return Boolean(C.ambientCtx);
  }
  function rebuildGrid() {
    if (!ensureLayers()) return;
    const w = window.innerWidth, h = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    C.gridW = w; C.gridH = h; C.gridDpr = dpr;
    const cv = C.ambientCanvas;
    cv.width = Math.max(1, Math.round(w * dpr));
    cv.height = Math.max(1, Math.round(h * dpr));
    cv.style.width = w + 'px'; cv.style.height = h + 'px';
    const step = Math.max(68, Math.min(96, w / 14));
    C.gridStep = step;
    const rows = [];
    for (let y = step * 0.5; y < h + step; y += step) {
      const row = [];
      for (let x = step * 0.5; x < w + step; x += step) row.push([x, y]);
      if (row.length) rows.push(row);
    }
    const flat = [], offsets = []; let n = 0;
    for (const row of rows) { offsets.push(n); for (const pt of row) { flat.push(pt[0], pt[1]); n++; } }
    const cand = [];
    const link = (r, c, r2, c2) => {
      if (r2 < 0 || r2 >= rows.length) return;
      if (c2 < 0 || c2 >= rows[r2].length) return;
      cand.push(offsets[r] + c, offsets[r2] + c2);
    };
    for (let r = 0; r < rows.length; r++) {
      for (let c = 0; c < rows[r].length; c++) {
        link(r, c, r, c + 1); link(r, c, r + 1, c - 1); link(r, c, r + 1, c); link(r, c, r + 1, c + 1);
      }
    }
    C.gridFlat = flat; C.gridCand = cand;
    C.disp = new Float32Array(Math.max(2, n * 2));
  }
  function drawAtmosphere() {
    if (!C.gridFlat || !C.ambientCtx || !C.gridW) return;
    const ctx = C.ambientCtx, dpr = C.gridDpr || 1, w = C.gridW, h = C.gridH;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const accent = getComputedStyle(root).getPropertyValue('--accent').trim() || '#5ec9a9';
    const accent2 = getComputedStyle(root).getPropertyValue('--accent-2').trim() || '#f97316';
    const step = C.gridStep || 80;
    const motion = !reduceMotion();
    const px = motion ? (C.pointerX ?? w * 0.5) : null;
    const py = motion ? (C.pointerY ?? h * 0.3) : null;
    const src = C.gridFlat, n = src.length / 2, out = C.disp;
    if (!out || out.length < n * 2) return;
    for (let i = 0; i < n; i++) {
      const x0 = src[i * 2], y0 = src[i * 2 + 1];
      let x = x0 + Math.sin(x0 * 0.018 + y0 * 0.011) * 7;
      let y = y0 + Math.cos(x0 * 0.012 - y0 * 0.02) * 6;
      if (motion) {
        const dx = x - px, dy = y - py, dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 260 && dist > 0.001) { const push = (1 - dist / 260) * 20; x += dx / dist * push; y += dy / dist * push; }
      }
      out[i * 2] = x; out[i * 2 + 1] = y;
    }
    const dark = root.dataset.connorTheme !== 'light';
    const cand = C.gridCand, maxD2 = step * step * 1.65;
    ctx.strokeStyle = accent; ctx.lineWidth = 1; ctx.globalAlpha = dark ? 0.11 : 0.08;
    ctx.beginPath();
    for (let k = 0; k < cand.length; k += 2) {
      const a = cand[k] * 2, b = cand[k + 1] * 2;
      const dx = out[a] - out[b], dy = out[a + 1] - out[b + 1];
      if (dx * dx + dy * dy < maxD2) { ctx.moveTo(out[a], out[a + 1]); ctx.lineTo(out[b], out[b + 1]); }
    }
    ctx.stroke();
    ctx.fillStyle = accent; ctx.globalAlpha = dark ? 0.34 : 0.25;
    ctx.beginPath();
    for (let i = 0; i < n; i++) { if (i % 7 === 0) continue; const x = out[i * 2], y = out[i * 2 + 1]; ctx.moveTo(x + 1.15, y); ctx.arc(x, y, 1.15, 0, Math.PI * 2); }
    ctx.fill();
    ctx.fillStyle = accent2; ctx.globalAlpha = dark ? 0.42 : 0.32;
    ctx.beginPath();
    for (let i = 0; i < n; i += 7) { const x = out[i * 2], y = out[i * 2 + 1]; ctx.moveTo(x + 1.5, y); ctx.arc(x, y, 1.5, 0, Math.PI * 2); }
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  function scheduleDraw() {
    if (C.drawPending) return;
    C.drawPending = true;
    requestAnimationFrame(() => { C.drawPending = false; drawAtmosphere(); });
  }
  function onPointerMove(e) {
    C.pointerX = e.clientX; C.pointerY = e.clientY;
    if (C.glow) {
      C.glow.style.setProperty('--pointer-x', (e.clientX / window.innerWidth * 100) + '%');
      C.glow.style.setProperty('--pointer-y', (e.clientY / window.innerHeight * 100) + '%');
    }
    if (!reduceMotion()) scheduleDraw();
  }
  function bindAtmosphere() {
    if (C.atmosphereBound) return;
    C.atmosphereBound = true;
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    let resizeTimer = null;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => { rebuildGrid(); scheduleDraw(); }, 150);
    }, { passive: true });
    rebuildGrid(); scheduleDraw();
  }
  // Keep the interface static and focused: no pointer tracking or animated grid.

  /* ---- Activity labels (mirrors ACTIVITY_LABELS in Python) ---- */
  const ACTIVITY_LABELS = {
    mcp: 'Authorized employee service (mcp)',
    rag: 'Policy search (rag)',
    ticket: 'Helpdesk ticket action (ticket)',
    conversational: 'Direct conversation reply (conversational)',
    concern: 'Workplace concern guidance (concern)',
    validation: 'Input validation (validation)',
    safety: 'Safety safeguard (safety)',
    scope: 'Topic scope (scope)',
    authorization: 'Employee authorization (authorization)',
    confirmation: 'Transcript confirmation (confirmation)',
    error: 'Request error (error)',
    unavailable: 'API unavailable (unavailable)',
    unknown: 'Unclassified (unknown)',
  };
  window.__connorActivityLabel = (route, refusal) => {
    if (refusal && route === 'rag') return 'Evidence check (refusal)';
    return ACTIVITY_LABELS[route] || ('Route ' + (route || 'unknown'));
  };

  /* ---- Chat tab spoken introduction player (gesture-unlocked, same-origin) ---- */
  function setIntroNote(text) {
    const el = byId('connor-intro-note');
    if (el) el.textContent = text;
  }
  function ensureIntroAudioEl() {
    let wrap = byId('connor-intro-player-wrap');
    if (!wrap) {
      const btn = byId('connor-intro-play');
      const host = btn ? (btn.closest('.connor-intro-bar') || btn.parentElement) : null;
      if (!host) return null;
      wrap = document.createElement('div');
      wrap.id = 'connor-intro-player-wrap';
      host.after(wrap);
    }
    let a = byId('connor-intro-player');
    if (!a) {
      a = document.createElement('audio');
      a.id = 'connor-intro-player';
      a.controls = true;
      a.preload = 'auto';
      a.setAttribute('aria-label', 'Spoken introduction player');
      wrap.appendChild(a);
    }
    return a;
  }
  async function playIntroFromChat(ev) {
    // Handle intro playback directly inside the real user gesture so browser
    // autoplay policies never block audio after a slow server round-trip.
    if (ev) {
      ev.preventDefault();
      ev.stopPropagation();
    }
    if (C.introLoading) return;
    const btn = byId('connor-intro-play');
    const a = ensureIntroAudioEl();
    if (!a) return;
    // Synchronously unlock audio element & AudioContext inside click gesture.
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) {
        if (!C.outCtx) C.outCtx = new AC();
        if (C.outCtx.state === 'suspended') C.outCtx.resume().catch(() => {});
      }
      if (!a.paused) {
        a.pause();
        a.currentTime = 0;
        setIntroNote('Introduction paused. Press Play introduction to hear it again.');
        if (btn) btn.textContent = 'Play introduction';
        return;
      }
    } catch (e) {}
    C.introLoading = true;
    if (btn) { btn.disabled = true; btn.textContent = 'Preparing...'; }
    setIntroNote('Preparing spoken introduction (Connor)...');
    try {
      const res = await fetch('/connor-voice/intro', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({}),
      });
      const data = await res.json().catch(() => ({ detail: 'Introduction synthesis failed.' }));
      if (!res.ok || !data.audio_base64) {
        throw new Error(data.detail || ('Introduction audio unavailable (HTTP ' + res.status + ').'));
      }
      if (C.introUrl) { URL.revokeObjectURL(C.introUrl); C.introUrl = null; }
      const raw = atob(data.audio_base64);
      const arr = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) arr[i] = raw.charCodeAt(i);
      C.introUrl = URL.createObjectURL(new Blob([arr], { type: data.audio_mime_type || 'audio/wav' }));
      a.src = C.introUrl;
      a.load();
      a.onplay = () => {
        setIntroNote('Playing introduction (Connor).');
        if (btn) btn.textContent = 'Stop introduction';
      };
      a.onpause = () => {
        if (a.ended) return;
        if (btn && !C.introLoading) btn.textContent = 'Play introduction';
      };
      a.onended = () => {
        setIntroNote('Introduction finished. Press Play introduction to listen again.');
        if (btn) btn.textContent = 'Play introduction';
      };
      a.onerror = () => {
        setIntroNote('Introduction audio could not play in this browser.');
        if (btn) btn.textContent = 'Play introduction';
      };
      try {
        await a.play();
      } catch (playErr) {
        setIntroNote('Introduction ready. Press play on the audio bar below.');
        if (btn) btn.textContent = 'Play introduction';
      }
    } catch (e) {
      setIntroNote(e.message || 'Introduction audio is unavailable. The full introduction is in the chat above.');
      if (btn) btn.textContent = 'Play introduction';
    } finally {
      C.introLoading = false;
      if (btn) btn.disabled = false;
    }
  }
  function bindIntroPlayer() {
    const btn = byId('connor-intro-play');
    if (btn && !btn.dataset.connorIntroBound) {
      btn.dataset.connorIntroBound = '1';
      btn.addEventListener('click', playIntroFromChat, true);
    }
  }

  /* ---- Continuous Voice Lifecycle (SceneSolver-grade continuity + recoverable 422s) ---- */
  const VAD_CFG = {
    minSpeechMs: 260,
    silenceHangMs: 750,
    maxUtterMs: 18000,
    turnCooldownMs: 450,
    minCompressedBytes: 700,
    minWavBytes: 256,
    errorDebounceMs: 2500,
    /* Barge-in: sustained non-echo speech interrupts a playing reply or a
       pending turn; the echo-tail window right after playback is stricter
       because speaker output decays in the room for a few hundred ms. */
    bargeSpeechMs: 300,
    bargeTailMs: 500,
    echoTailMs: 350,
    processBargeMs: 450,
    echoCorrMin: 0.7,
  };

  function status(text, state) {
    const e = byId('connor-voice-status');
    if (e) {
      e.textContent = text;
      e.dataset.state = state || 'idle';
    }
  }
  function appendLine(who, text, kind) {
    const box = byId('connor-voice-log');
    if (!box) return;
    const row = document.createElement('div');
    row.className = 'connor-voice-line';
    row.dataset.who = kind || (who === 'YOU' ? 'you' : (who === 'C.O.N.N.O.R.' || who === 'CONNOR') ? 'assistant' : 'meta');
    const label = document.createElement('small');
    label.textContent = who;
    const body = document.createElement('div');
    body.textContent = text;
    row.append(label, body);
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;
  }
  function appendRecoverableNotice(message, severity) {
    const now = performance.now();
    // Deduplicate repeated notices for the same failed segment.
    if (C.lastErrorMsg === message && (now - (C.lastErrorAt || 0)) < VAD_CFG.errorDebounceMs) {
      return;
    }
    C.lastErrorMsg = message;
    C.lastErrorAt = now;
    if (severity === 'error') {
      appendLine('VOICE ERROR', message, 'error');
    } else {
      appendLine('VOICE NOTICE', message, 'notice');
    }
  }
  function clearRecoveryTimer() {
    if (C.recoveryTimer) { clearTimeout(C.recoveryTimer); C.recoveryTimer = 0; }
  }
  function isAudioPlaying() {
    return Boolean(C.audio && !C.audio.paused && !C.audio.ended);
  }
  function rmsFromAnalyser(an) {
    if (!an) return 0;
    const buf = new Uint8Array(an.fftSize);
    an.getByteTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sum += v * v;
    }
    return Math.sqrt(sum / buf.length);
  }
  /* Microphone gate. The mic stays live while CONNOR speaks or processes so
     barge-in can interrupt; it is only muted around session start (intro
     fetch) and the low-confidence confirmation row. Echo suppression is handled
     by the vadTick echo gate plus the server-side transcript check. */
  function setMicEnabled(on) {
    C.micOn = on !== false;
    if (C.stream) C.stream.getTracks().forEach((t) => { t.enabled = C.micOn; });
  }
  /* Barge-in echo gate: keep short envelopes of microphone energy and of the
     reply's own output energy. If they rise and fall together the microphone is
     hearing Connor's TTS (echo), not the user, so barge-in stays suppressed. */
  function pushEnv(ring, value) {
    if (!ring) return;
    ring.push(value);
    if (ring.length > 12) ring.shift();
  }
  function envCorrelation(a, b) {
    const n = Math.min(a.length, b.length);
    if (n < 6) return 0;
    const x = a.slice(-n), y = b.slice(-n);
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += x[i]; sy += y[i]; }
    const mx = sx / n, my = sy / n;
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) { const px = x[i] - mx, py = y[i] - my; num += px * py; dx += px * px; dy += py * py; }
    if (dx <= 1e-8 || dy <= 1e-8) return 0;
    return num / Math.sqrt(dx * dy);
  }
  function looksLikeEcho() {
    if (!C.micEnv || !C.outEnv || C.micEnv.length < 6 || !C.outEnv.length) return false;
    if (Math.max.apply(null, C.outEnv) < 0.01) return false;
    return envCorrelation(C.micEnv, C.outEnv) >= VAD_CFG.echoCorrMin;
  }
  function resumeListening(delayMs) {
    clearRecoveryTimer();
    const wait = delayMs == null ? 350 : delayMs;
    C.recoveryTimer = setTimeout(() => {
      C.recoveryTimer = 0;
      if (!C.active || C.ending || C.openingInFlight || C.processing || C.awaitingConfirm || isAudioPlaying()) return;
      C.speechSince = 0;
      C.silenceSince = 0;
      setMicEnabled(true);
      status('Listening · speak naturally', 'listening');
    }, wait);
  }
  function ensureOutCtx() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!C.outCtx) C.outCtx = new AC();
      if (C.outCtx.state === 'suspended') {
        C.outCtx.resume().then(attachOutGraph).catch(() => {});
      }
      attachOutGraph();
    } catch (e) {}
  }
  function attachOutGraph() {
    if (!C.audio || C.audio.__connorSource || !C.outCtx || C.outCtx.state !== 'running') return;
    try {
      const src = C.outCtx.createMediaElementSource(C.audio);
      C.outAnalyser = C.outCtx.createAnalyser();
      C.outAnalyser.fftSize = 1024;
      src.connect(C.outAnalyser);
      C.outAnalyser.connect(C.outCtx.destination);
      C.audio.__connorSource = src;
    } catch (e) {
      console.log('[CONNOR voice] output analyser unavailable', e);
    }
  }
  function ensurePlaybackElement() {
    if (C.audio) return C.audio;
    let a = byId('connor-playback-audio');
    if (!a) {
      a = document.createElement('audio');
      a.id = 'connor-playback-audio';
      a.preload = 'auto';
      a.style.display = 'none';
      document.body.appendChild(a);
    }
    C.audio = a;
    return a;
  }
  function unlockVoicePlayback() {
    ensureOutCtx();
    const a = ensurePlaybackElement();
    try {
      a.muted = true;
      const p = a.play();
      if (p && typeof p.then === 'function') {
        p.then(() => { a.pause(); a.currentTime = 0; a.muted = false; }).catch(() => { a.muted = false; });
      } else {
        a.muted = false;
      }
    } catch (e) {
      a.muted = false;
    }
  }
  function stopPlayback(fromEnd) {
    let had = false;
    C.playbackToken = (C.playbackToken || 0) + 1;
    C.playEndedAt = performance.now();
    if (C.audio) {
      if (!C.audio.paused || C.audio.src) had = true;
      try {
        C.audio.onplay = null;
        C.audio.onended = null;
        C.audio.onerror = null;
        C.audio.pause();
        C.audio.currentTime = 0;
        C.audio.removeAttribute('src');
        C.audio.load();
      } catch (e) {}
    }
    if (C.audioUrl) {
      URL.revokeObjectURL(C.audioUrl);
      C.audioUrl = null;
    }
    const replay = byId('connor-replay');
    if (replay && !fromEnd) replay.hidden = true;
    const stop = byId('connor-voice-stop');
    if (stop) stop.disabled = true;
    if (C.openingInFlight && !fromEnd) {
      C.openingInFlight = false;
      C.openingDone = true;
    }
    if (had && C.active && !fromEnd && !C.processing && !C.awaitingConfirm) {
      resumeListening(200);
    }
    return had;
  }
  async function playWavBase64(b64, note, onComplete) {
    stopPlayback(false);
    const myToken = C.playbackToken = (C.playbackToken || 0) + 1;
    if (!b64) {
      if (onComplete) onComplete();
      return;
    }
    let blob;
    try {
      const raw = atob(b64);
      const arr = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) arr[i] = raw.charCodeAt(i);
      blob = new Blob([arr], { type: 'audio/wav' });
    } catch (e) {
      appendRecoverableNotice('Playback audio data was invalid.', 'notice');
      if (onComplete) onComplete();
      return;
    }
    const a = ensurePlaybackElement();
    C.audioUrl = URL.createObjectURL(blob);
    a.muted = false;
    a.src = C.audioUrl;
    const stop = byId('connor-voice-stop');
    if (stop) stop.disabled = false;
    const replay = byId('connor-replay');
    if (replay) replay.hidden = true;
    let finished = false;
    const done = () => {
      if (finished || myToken !== C.playbackToken) return;
      finished = true;
      stopPlayback(false);
      if (onComplete) onComplete();
      else resumeListening(350);
    };
    a.onplay = () => {
      if (myToken !== C.playbackToken) return;
      ensureOutCtx();
      // Barge-in: the mic stays live during playback; vadTick only treats
      // sustained, non-echo speech as an interruption.
      setMicEnabled(true);
      C.playEndedAt = 0;
      C.micEnv = [];
      C.outEnv = [];
      status('Connor is speaking · speak to interrupt', 'speaking');
    };
    a.onended = done;
    a.onerror = () => {
      if (myToken !== C.playbackToken) return;
      C.replayB64 = b64;
      const replayBtn = byId('connor-replay');
      if (replayBtn) { replayBtn.hidden = false; replayBtn.textContent = '▶ Play reply once'; }
      appendRecoverableNotice('Playback failed. Press Play reply once to listen.', 'notice');
      if (onComplete) onComplete();
      else resumeListening(350);
    };
    try {
      await a.play();
    } catch (err) {
      if (myToken !== C.playbackToken) return;
      C.replayB64 = b64;
      const replayBtn = byId('connor-replay');
      if (replayBtn) { replayBtn.hidden = false; replayBtn.textContent = '▶ Play reply once'; }
      status('Playback blocked · press Play reply once', 'notice');
      appendLine('PLAYBACK', note || 'The browser blocked automatic playback. Press ▶ Play reply once to hear this answer.', 'notice');
      if (onComplete) onComplete();
      else resumeListening(450);
    }
  }
  function showExchange(data) {
    console.log('[CONNOR voice] turn', data.turn_id || '-', 'route', data.route || 'unknown');
    if (data.transcript) appendLine('YOU', data.transcript, 'you');
    if (data.answer) { appendLine('C.O.N.N.O.R.', data.answer, 'assistant'); C.lastAnswer = data.answer; }
    if (data.citations && data.citations.length) {
      appendLine('SOURCES', data.citations.map((x) => [x.title, x.section, x.source_path].filter(Boolean).join(' · ')).join('\n'), 'meta');
    }
    const label = window.__connorActivityLabel(data.route || 'unknown', Boolean(data.refusal));
    appendLine('AGENT ACTIVITY', label + ' · ' + (data.refusal ? 'Guardrail refusal' : 'response approved') + ((data.tools && data.tools.length) ? ' · Tools: ' + data.tools.join(', ') : ''), 'meta');
    if (data.audio_base64) {
      playWavBase64(data.audio_base64);
    } else {
      resumeListening(250);
    }
  }
  function appendConfirmRow(sid, transcript) {
    const box = byId('connor-voice-log');
    if (!box) return;
    C.awaitingConfirm = true;
    setMicEnabled(false);
    const row = document.createElement('div');
    row.className = 'connor-voice-line connor-confirm';
    row.dataset.who = 'notice';
    const label = document.createElement('small');
    label.textContent = 'CONFIRM HEARD';
    const body = document.createElement('div');
    body.textContent = '"' + transcript + '" - I was not sure I heard that correctly. Confirm to send it as-is, or retry the question.';
    const actions = document.createElement('div');
    actions.className = 'connor-confirm-actions';
    const ok = document.createElement('button');
    ok.type = 'button'; ok.textContent = 'Confirm & send';
    const retry = document.createElement('button');
    retry.type = 'button'; retry.textContent = 'Retry (discard)';
    actions.append(ok, retry);
    row.append(label, body, actions);
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;
    const done = () => { C.awaitingConfirm = false; row.remove(); };
    ok.addEventListener('click', async () => {
      ok.disabled = true; retry.disabled = true;
      status('Confirming transcript...', 'confirming');
      try {
        const res = await fetch('/connor-voice/confirm', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'same-origin',
          body: JSON.stringify({ session_id: sid, transcript: transcript }),
        });
        const data = await res.json().catch(() => ({ detail: 'Confirmation failed.' }));
        if (!res.ok) throw new Error(data.detail || ('Confirmation failed (HTTP ' + res.status + ').'));
        done();
        showExchange(data);
      } catch (e) {
        done();
        appendRecoverableNotice(e.message || 'Confirmation failed. Please try again.', 'error');
        status('Please try your question again.', 'notice');
        resumeListening(900);
      }
    });
    retry.addEventListener('click', () => {
      done();
      resumeListening(150);
    });
    status('Did I hear that correctly? Confirm or retry.', 'confirming');
  }
  async function fetchDeadline(url, options, ms, label) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), ms);
    try {
      return await fetch(url, { ...options, signal: ctl.signal });
    } catch (e) {
      if (ctl.signal.aborted) {
        throw new Error(label + ' timed out after ' + Math.round(ms / 1000) + ' seconds. Check the connection and try again.');
      }
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }
  async function createSession() {
    const opts = { cache: 'no-store', credentials: 'same-origin' };
    const probe = await fetchDeadline('/connor-voice/health', { ...opts, method: 'GET' }, 10000, 'Voice service check');
    if (!probe.ok) {
      const body = (await probe.text()).slice(0, 180);
      throw new Error('Voice service check returned HTTP ' + probe.status + (body ? ' · ' + body : '') + '.');
    }
    const r = await fetchDeadline('/connor-voice/session', { ...opts, method: 'POST' }, 10000, 'Voice session creation');
    if (!r.ok) {
      const body = (await r.text()).slice(0, 180);
      throw new Error('Voice session creation returned HTTP ' + r.status + (body ? ' · ' + body : '') + '.');
    }
    const j = await r.json();
    if (!j.session_id) throw new Error('Voice service did not create a session.');
    return j;
  }
  function chooseMime() {
    const m = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4', 'audio/webm'];
    for (const t of m) {
      try { if (MediaRecorder.isTypeSupported(t)) return t; } catch (e) {}
    }
    return '';
  }

  /* Two-way visualization decoupled from VAD RMS calculation so state changes
     (like recoverable errors) can never freeze microphone detection. */
  function draw() {
    const canvas = byId('connor-voice-wave');
    if (!canvas) { if (C.active) C.raf = requestAnimationFrame(draw); return; }
    const state = byId('connor-voice-status')?.dataset.state || 'idle';
    const ctx = canvas.getContext('2d');
    const dpr = devicePixelRatio || 1;
    const w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
    if (canvas.width !== Math.round(w) || canvas.height !== Math.round(h)) {
      canvas.width = Math.round(w); canvas.height = Math.round(h);
    }
    ctx.clearRect(0, 0, w, h);
    const css = getComputedStyle(root);
    const accent = css.getPropertyValue('--accent').trim() || '#5ec9a9';
    const accent2 = css.getPropertyValue('--accent-2').trim() || '#f97316';
    const speakColor = css.getPropertyValue('--speak').trim() || '#fb923c';
    const muted = css.getPropertyValue('--muted').trim() || '#888';
    const notice = css.getPropertyValue('--notice').trim() || '#fbbf24';
    const danger = css.getPropertyValue('--danger').trim() || '#f87171';
    let analyser = null, color = accent;
    if (state === 'speaking') { analyser = C.outAnalyser; color = speakColor; }
    else if (state === 'speech') { analyser = C.analyser; color = accent2; }
    else if (state === 'listening') { analyser = C.analyser; color = accent; }

    ctx.strokeStyle = muted; ctx.globalAlpha = 0.2; ctx.lineWidth = 1 * dpr;
    ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke(); ctx.globalAlpha = 1;

    if (analyser) {
      const a = new Uint8Array(analyser.fftSize);
      analyser.getByteTimeDomainData(a);
      ctx.strokeStyle = color; ctx.lineWidth = 2.2 * dpr; ctx.beginPath();
      for (let i = 0; i < a.length; i++) {
        const x = i * w / (a.length - 1);
        const y = h / 2 + (a[i] - 128) * h * 0.36 / 128;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    } else if (state === 'processing' || state === 'confirming' || state === 'connecting' || state === 'calibrating') {
      const t = (Date.now() % 1300) / 1300, x = t * w;
      ctx.strokeStyle = accent2; ctx.globalAlpha = 0.85; ctx.lineWidth = 2.5 * dpr;
      ctx.beginPath(); ctx.moveTo(x, h * 0.2); ctx.lineTo(x, h * 0.8); ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillStyle = muted; ctx.font = Math.max(10, 11 * dpr) + 'px monospace';
      ctx.fillText(state.toUpperCase(), 12 * dpr, h * 0.54);
    } else {
      ctx.strokeStyle = state === 'error' ? danger : (state === 'notice' ? notice : muted);
      ctx.globalAlpha = 0.65; ctx.lineWidth = 1.6 * dpr;
      ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke(); ctx.globalAlpha = 1;
    }
    if (C.active) C.raf = requestAnimationFrame(draw);
  }

  function startRecording() {
    if (!C.active || C.ending || C.openingInFlight || C.processing || C.awaitingConfirm || C.recorder || !C.stream) return;
    if (performance.now() < (C.turnCooldownUntil || 0)) return;
    const mime = chooseMime();
    let rec;
    try {
      rec = new MediaRecorder(C.stream, mime ? { mimeType: mime, audioBitsPerSecond: 64000 } : undefined);
    } catch (e) {
      try { rec = new MediaRecorder(C.stream); } catch (e2) {
        status('This browser cannot record a supported microphone format.', 'error');
        return;
      }
    }
    C.recorder = rec;
    C.chunks = [];
    C.startedAt = Date.now();
    rec.ondataavailable = (e) => { if (e.data && e.data.size) C.chunks.push(e.data); };
    rec.onerror = () => {
      C.recorder = null; C.chunks = []; C.speechSince = 0; C.silenceSince = 0;
      if (C.active && !C.processing) resumeListening(300);
    };
    rec.onstop = () => {
      const spokenMs = C.startedAt ? (Date.now() - C.startedAt) : 0;
      const type = rec.mimeType || mime || 'application/octet-stream';
      const blob = new Blob(C.chunks, { type });
      C.recorder = null; C.chunks = [];
      C.speechSince = 0; C.silenceSince = 0;
      if (!C.active || C.ending || C.openingInFlight || C.awaitingConfirm) return;
      const minBytes = type.includes('wav') ? VAD_CFG.minWavBytes : VAD_CFG.minCompressedBytes;
      if (spokenMs < VAD_CFG.minSpeechMs || blob.size < minBytes) {
        // Brief noise burst: return to listening without polluting the log with errors.
        resumeListening(120);
        return;
      }
      sendTurn(blob, type);
    };
    rec.start(160);
    status('Speech detected · recording', 'speech');
  }
  function stopRecording() {
    if (C.recorder && C.recorder.state === 'recording') {
      try { C.recorder.stop(); } catch (e) { C.recorder = null; C.chunks = []; }
    }
  }

  async function sendTurn(blob, mime) {
    if (!C.active || C.ending || C.processing || C.openingInFlight) return;
    C.processing = true;
    C.turnCooldownUntil = performance.now() + VAD_CFG.turnCooldownMs;
    // The mic stays live while the turn is pending: vadTick treats sustained
    // speech as a barge-in and aborts this request so the new input wins.
    const id = String(++C.turn);
    status('Processing your request...', 'processing');
    const ctl = new AbortController();
    C.request = ctl;
    let shouldAutoResume = false;
    let resumeDelay = 350;
    try {
      const res = await fetch('/connor-voice/turn', {
        method: 'POST',
        headers: { 'Content-Type': mime, 'X-Connor-Session': C.session, 'X-Connor-Turn': id },
        body: blob,
        credentials: 'same-origin',
        signal: ctl.signal,
      });
      const data = await res.json().catch(() => ({ detail: 'Voice server returned invalid data.' }));
      if (!C.active || C.ending || id !== String(C.turn)) return;
      if (!res.ok) {
        const code = String(data.error_code || (res.status === 410 ? 'session_expired' : ''));
        const recoverable = data.recoverable !== false && res.status !== 410 && code !== 'session_expired';
        if (!recoverable) {
          const msg = data.detail || 'Voice session expired. Start a new session.';
          appendLine('VOICE ERROR', msg, 'error');
          await end();
          status(msg, 'error');
          return;
        }
        // Recoverable failure (e.g. HTTP 422 empty/unintelligible/invalid audio):
        // preserve session ID and valid history, notify once, resume listening.
        const msg = data.detail || 'I could not understand that. Please try again.';
        if (code === 'no_speech' || code === 'too_short' || code === 'duplicate_turn') {
          status(msg + ' Listening again...', 'notice');
          shouldAutoResume = true;
          resumeDelay = 900;
        } else {
          appendRecoverableNotice(msg, 'notice');
          status(msg + ' Listening again...', 'notice');
          shouldAutoResume = true;
          resumeDelay = 1200;
        }
        return;
      }
      if (data.received_audio_bytes !== blob.size) {
        appendRecoverableNotice('Audio transfer check failed. Please repeat your question.', 'notice');
        status('Please try your question again.', 'notice');
        shouldAutoResume = true;
        resumeDelay = 900;
        return;
      }
      if (data.needs_confirmation) {
        console.log('[CONNOR voice] held transcript for confirmation', data.transcript || '');
        appendConfirmRow(data.session_id || C.session, String(data.transcript || ''));
        return;
      }
      showExchange(data);
    } catch (e) {
      if (e.name !== 'AbortError' && C.active && !C.ending) {
        const msg = e.message || 'Voice request failed. Please try again.';
        appendRecoverableNotice(msg, 'error');
        status('Voice error · resuming listening...', 'error');
        shouldAutoResume = true;
        resumeDelay = 1500;
      }
    } finally {
      C.processing = false;
      C.request = null;
      C.speechSince = 0;
      C.silenceSince = 0;
      C.turnCooldownUntil = performance.now() + VAD_CFG.turnCooldownMs;
      if (shouldAutoResume && C.active && !C.ending && !C.awaitingConfirm && !isAudioPlaying()) {
        resumeListening(resumeDelay);
      } else if (C.active && !C.ending && !C.awaitingConfirm && !C.openingInFlight && !isAudioPlaying()
                 && byId('connor-voice-status')?.dataset.state === 'processing') {
        resumeListening(250);
      }
    }
  }

  async function requestVoiceIntro(token) {
    if (!C.active || C.ending || token !== C.startToken) return;
    C.openingInFlight = true;
    C.openingDone = false;
    setMicEnabled(false);
    status('Starting introduction...', 'processing');
    try {
      const res = await fetchDeadline('/connor-voice/intro', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ session_id: C.session }),
      }, 45000, 'Introduction synthesis');
      if (!C.active || C.ending || token !== C.startToken) return;
      const data = await res.json().catch(() => ({}));
      const introText = data.intro_text || '';
      if (introText && !C.introShown) {
        appendLine('C.O.N.N.O.R.', introText, 'assistant');
        C.introShown = true;
      }
      if (res.ok && data.audio_base64) {
        await playWavBase64(
          data.audio_base64,
          'The browser blocked automatic playback. Press ▶ Play reply once to hear the introduction.',
          () => {
            C.openingInFlight = false;
            C.openingDone = true;
            if (C.active && !C.ending) resumeListening(350);
          }
        );
      } else {
        C.openingInFlight = false;
        C.openingDone = true;
        if (C.active && !C.ending) {
          appendRecoverableNotice(data.detail || 'Introduction audio is unavailable; you can begin speaking.', 'notice');
          resumeListening(400);
        }
      }
    } catch (e) {
      if (token !== C.startToken) return;
      C.openingInFlight = false;
      C.openingDone = true;
      if (C.active && !C.ending) {
        appendRecoverableNotice(e.message || 'Introduction audio could not be loaded; you can begin speaking.', 'notice');
        resumeListening(400);
      }
    }
  }

  function vadTick() {
    if (!C.active || C.ending || !C.analyser) return;
    // Always sample microphone RMS independently of rendering state.
    const r = rmsFromAnalyser(C.analyser);
    C.rms = r;
    const now = performance.now();
    const playing = isAudioPlaying();
    if ((C.openingInFlight || !C.openingDone || C.awaitingConfirm || C.micOn === false) && !playing) {
      C.speechSince = 0;
      C.silenceSince = 0;
      return;
    }
    // Keep mic/output energy envelopes aligned for the echo gate while the
    // reply plays, plus a short tail while room echo decays after playback.
    if (playing) {
      pushEnv(C.micEnv, r);
      pushEnv(C.outEnv, C.outAnalyser ? rmsFromAnalyser(C.outAnalyser) : 0);
      C.playEndedAt = 0;
    } else if (C.playEndedAt && (now - C.playEndedAt) < VAD_CFG.echoTailMs) {
      pushEnv(C.micEnv, r);
      pushEnv(C.outEnv, 0);
    } else if (C.micEnv && C.micEnv.length) {
      C.micEnv.length = 0;
      C.outEnv.length = 0;
    }
    if (C.processing) {
      // Barge-in while a turn is pending: sustained speech aborts the in-flight
      // request so the new input is processed immediately; a late reply from
      // the aborted request is discarded client-side.
      if (r > C.startThreshold) {
        if (!C.speechSince) C.speechSince = now;
        if (now - C.speechSince >= VAD_CFG.processBargeMs) {
          C.speechSince = 0;
          C.silenceSince = 0;
          if (C.request) { try { C.request.abort(); } catch (e) {} }
          appendRecoverableNotice('Stopped the pending reply to listen to you.', 'notice');
          status('Interrupted · listening', 'listening');
        }
      } else {
        C.speechSince = 0;
      }
      return;
    }
    if (playing) {
      // Barge-in during playback: only sustained, non-echo speech interrupts,
      // so Connor's own TTS leaking into the mic never stops the reply.
      const tail = Boolean(C.playEndedAt) && (now - C.playEndedAt) < VAD_CFG.echoTailMs;
      const need = tail ? VAD_CFG.bargeTailMs : VAD_CFG.bargeSpeechMs;
      if (r > C.startThreshold && !looksLikeEcho()) {
        if (!C.speechSince) C.speechSince = now;
        if (now - C.speechSince >= need) {
          C.speechSince = 0;
          C.silenceSince = 0;
          stopPlayback(false);
          appendRecoverableNotice('Stopped Connor\u2019s reply to listen to you.', 'notice');
          status('Interrupted · listening', 'listening');
        }
      } else {
        C.speechSince = 0;
      }
      return;
    }
    if (!C.recorder) {
      if (now < (C.turnCooldownUntil || 0)) return;
      if (r > C.startThreshold) {
        if (!C.speechSince) C.speechSince = now;
        if (now - C.speechSince >= 90) {
          C.silenceSince = 0;
          startRecording();
        }
      } else {
        C.speechSince = 0;
      }
    } else {
      if (r < C.stopThreshold) {
        if (!C.silenceSince) C.silenceSince = now;
        if (now - C.silenceSince >= VAD_CFG.silenceHangMs) {
          C.speechSince = 0;
          C.silenceSince = 0;
          stopRecording();
        }
      } else {
        C.silenceSince = 0;
      }
      if (C.startedAt && (Date.now() - C.startedAt) > VAD_CFG.maxUtterMs) {
        C.speechSince = 0;
        C.silenceSince = 0;
        stopRecording();
      }
    }
  }

  async function start() {
    if (C.active || C.starting) return;
    C.starting = true;
    const token = C.startToken = (C.startToken || 0) + 1;
    const st = byId('connor-voice-start'), en = byId('connor-voice-end');
    if (st) st.disabled = true;
    if (en) en.disabled = false;
    // Synchronously unlock playback inside the click gesture so the intro speaks immediately.
    unlockVoicePlayback();
    status('Connecting to the voice service...', 'connecting');
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Microphone capture requires a secure browser origin.');
      }
      const created = await createSession();
      C.session = created.session_id;
      C.pendingIntroText = created.intro_text || '';
      if (token !== C.startToken || !C.starting) {
        const staleSession = C.session; C.session = '';
        if (staleSession) fetch('/connor-voice/session/' + encodeURIComponent(staleSession), { method: 'DELETE', credentials: 'same-origin' }).catch(() => {});
        return;
      }
      status('Waiting for microphone permission...', 'requesting');
      const mic = navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
      mic.then((stream) => { if (token !== C.startToken || !C.starting) stream.getTracks().forEach((t) => t.stop()); }).catch(() => {});
      let micTimer, stream;
      try {
        stream = await Promise.race([
          mic,
          new Promise((_, reject) => {
            micTimer = setTimeout(() => reject(new Error('Microphone permission is taking too long. Allow microphone access in the browser prompt, or press End session and retry.')), 30000);
          }),
        ]);
      } finally { clearTimeout(micTimer); }
      if (token !== C.startToken || !C.starting) { stream.getTracks().forEach((t) => t.stop()); return; }
      C.stream = stream;
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) throw new Error('This browser does not support live audio capture.');
      C.ctx = new AC();
      let audioTimer;
      try {
        await Promise.race([
          C.ctx.resume(),
          new Promise((_, reject) => {
            audioTimer = setTimeout(() => reject(new Error('Browser audio could not start. Check microphone permissions and retry.')), 8000);
          }),
        ]);
      } finally { clearTimeout(audioTimer); }
      if (token !== C.startToken || !C.starting) return;
      C.source = C.ctx.createMediaStreamSource(C.stream);
      C.analyser = C.ctx.createAnalyser();
      C.analyser.fftSize = 1024;
      C.source.connect(C.analyser);
      status('Calibrating microphone...', 'calibrating');
      const calibration = [];
      for (let i = 0; i < 12; i++) {
        if (token !== C.startToken || !C.starting) { stream.getTracks().forEach((t) => t.stop()); return; }
        calibration.push(rmsFromAnalyser(C.analyser));
        await new Promise((r) => setTimeout(r, 35));
      }
      calibration.sort((a, b) => a - b);
      C.noiseFloor = Math.max(0.003, calibration[Math.floor(calibration.length * 0.5)] || 0.003);
      C.startThreshold = Math.max(0.012, C.noiseFloor * 3.4);
      C.stopThreshold = Math.max(0.008, C.noiseFloor * 1.8);
      C.starting = false;
      C.active = true;
      C.ending = false;
      C.turn = 0;
      C.speechSince = 0;
      C.silenceSince = 0;
      C.processing = false;
      C.awaitingConfirm = false;
      C.introShown = false;
      C.openingDone = false;
      C.openingInFlight = true;
      C.lastErrorMsg = '';
      C.lastErrorAt = 0;
      C.replayB64 = '';
      C.turnCooldownUntil = 0;
      C.playEndedAt = 0;
      C.micEnv = [];
      C.outEnv = [];
      // Show initial introduction exactly once immediately on start, while mic stays muted.
      setMicEnabled(false);
      if (C.pendingIntroText) {
        appendLine('C.O.N.N.O.R.', C.pendingIntroText, 'assistant');
        C.introShown = true;
      }
      draw();
      C.vad = setInterval(vadTick, 70);
      await requestVoiceIntro(token);
    } catch (e) {
      if (token !== C.startToken) return;
      C.starting = false;
      const raw = e.message || 'Microphone permission failed.';
      let message = raw;
      if (/not ?found|NotFound/i.test(raw)) message = 'No microphone was found on this device. Connect a microphone and press Start again, or use text conversation.';
      else if (/permission|denied|NotAllowed/i.test(raw)) message = 'Microphone permission was denied. Allow microphone access in your browser, then press Start again.';
      else if (/secure|HTTPS/i.test(raw)) message = 'Microphone capture requires a secure browser origin (HTTPS or localhost).';
      console.error('[CONNOR voice]', raw, e);
      status(message, 'error');
      appendLine('VOICE ERROR', message, 'error');
      if (C.session) { fetch('/connor-voice/session/' + encodeURIComponent(C.session), { method: 'DELETE', credentials: 'same-origin' }).catch(() => {}); C.session = ''; }
      stopTracks();
      if (st) st.disabled = false;
      if (en) en.disabled = true;
    }
  }
  function stopTracks() {
    clearRecoveryTimer();
    if (C.stream) C.stream.getTracks().forEach((t) => { try { t.stop(); } catch (e) {} });
    C.stream = null;
    if (C.source) try { C.source.disconnect(); } catch (e) {}
    C.source = null;
    C.analyser = null;
    if (C.ctx) { C.ctx.close().catch(() => {}); C.ctx = null; }
    if (C.raf) cancelAnimationFrame(C.raf);
    C.raf = 0;
    if (C.vad) clearInterval(C.vad);
    C.vad = null;
  }
  async function end() {
    if (!C.active && !C.session && !C.starting) return;
    C.ending = true;
    C.starting = false;
    C.startToken = (C.startToken || 0) + 1;
    C.active = false;
    C.openingInFlight = false;
    C.openingDone = false;
    C.processing = false;
    C.awaitingConfirm = false;
    clearRecoveryTimer();
    if (C.request) { C.request.abort(); C.request = null; }
    stopPlayback(true);
    if (C.recorder && C.recorder.state === 'recording') {
      C.recorder.onstop = null;
      try { C.recorder.stop(); } catch (e) {}
    }
    C.recorder = null;
    C.chunks = [];
    stopTracks();
    const sid = C.session; C.session = '';
    if (sid) {
      try { await fetch('/connor-voice/session/' + encodeURIComponent(sid), { method: 'DELETE', credentials: 'same-origin' }); } catch (e) {}
    }
    const st = byId('connor-voice-start'), en = byId('connor-voice-end');
    if (st) st.disabled = false;
    if (en) en.disabled = true;
    status('Session ended · microphone released', 'ended');
    C.ending = false;
  }
  function bindVoice() {
    const st = byId('connor-voice-start'), en = byId('connor-voice-end'), stop = byId('connor-voice-stop'), replay = byId('connor-replay');
    if (st && !st.dataset.bound) { st.dataset.bound = '1'; st.addEventListener('click', start); }
    if (en && !en.dataset.bound) { en.dataset.bound = '1'; en.addEventListener('click', end); }
    if (stop && !stop.dataset.bound) { stop.dataset.bound = '1'; stop.addEventListener('click', () => { stopPlayback(false); }); }
    if (replay && !replay.dataset.bound) { replay.dataset.bound = '1'; replay.addEventListener('click', () => { if (C.replayB64) playWavBase64(C.replayB64, 'Manual replay of the last reply.'); }); }
  }

  function bindTheme() {
    syncThemeButton();
    const b = byId('connor-theme-toggle');
    if (b && !b.dataset.bound) {
      b.dataset.bound = '1';
      b.addEventListener('click', () => {
        const cur = root.dataset.connorTheme;
        applyTheme(cur === 'light' ? 'dark' : (cur === 'dark' ? 'metallic' : 'light'));
      });
    }
  }
  bindTheme();
  bindVoice();
  bindIntroPlayer();

  // Composer keyboard contract: Enter sends; Shift+Enter inserts a newline.
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || e.isComposing) return;
    const ta = e.target;
    if (!ta || ta.tagName !== 'TEXTAREA') return;
    if (!ta.offsetParent) return;
    if (e.shiftKey) {
      e.preventDefault();
      e.stopPropagation();
      const start = ta.selectionStart, end = ta.selectionEnd;
      const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
      setter.call(ta, ta.value.slice(0, start) + '\n' + ta.value.slice(end));
      ta.selectionStart = ta.selectionEnd = start + 1;
      ta.dispatchEvent(new Event('input', { bubbles: true }));
      return;
    }
    const send = [...document.querySelectorAll('button')].find((b) => (b.textContent || '').trim() === 'Send');
    if (!send) return;
    e.preventDefault();
    e.stopPropagation();
    send.click();
  }, true);

  new MutationObserver(() => {
    bindTheme();
    bindVoice();
    bindIntroPlayer();
  }).observe(document.body, { childList: true, subtree: true });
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
    if meta["refusal"]:
        refused = ("Guardrail refusal", "A safeguard withheld this answer (no policy claim was made).")
        pill_cls = "connor-pill connor-pill-warn"
    else:
        refused = ("Response approved", "The answer passed the grounding, citation and authorization checks.")
        pill_cls = "connor-pill"
    return (f'<div><div class="connor-section-title">Sources &amp; activity</div>'
            f'<span class="connor-pill" title="Technical route value: {html.escape(route)}">{html.escape(friendly)}</span>'
            f'<span class="{pill_cls}" title="{html.escape(refused[1])}">{refused[0]}</span>'
            f'<div class="connor-source-grid" style="margin-top:10px">{source_html}</div>'
            f'<div class="connor-tools"><b>Agent activity</b> · {tool_text}</div></div>')


class ConnorGradioUI:
    """Build the workspace and callbacks; all business rules remain in FastAPI."""

    def __init__(self, api_url: str | None = None, *, session: Any = requests,
                 gradio_module: Any | None = None, audio_directory: str | Path | None = None):
        self.api_url = _validate_api_url(api_url or local_api_url())
        self.session = session
        self.voice_enabled = os.getenv("CONNOR_ENABLE_VOICE", "true").strip().lower() not in {"0", "false", "no", "off"}
        self.voice_store = None
        self._voice_routes_app = None
        self._chat_lock = threading.Lock()
        self._intro_lock = threading.Lock()
        self._intro_wav_bytes: bytes | None = None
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
        kwargs = {"title": "CONNOR · Workplace support", "css": CSS}
        try:
            with gr.Blocks(**kwargs, js=APP_JS, head=HEAD_HTML) as demo:
                self._build_ui(gr)
        except TypeError:
            try:
                with gr.Blocks(**kwargs, js=APP_JS) as demo:
                    self._build_ui(gr)
            except TypeError:
                with gr.Blocks(**kwargs) as demo:
                    self._build_ui(gr)
        return demo

    def _build_ui(self, gr):
        gr.HTML(
            """<div class="connor-shell">
  <header class="connor-nav">
    <div class="connor-brand">
      <div class="connor-mark" aria-hidden="true">C</div>
      <div class="connor-brand-meta">
        <div class="connor-name">C.O.N.N.O.R.</div>
        <div class="connor-sub">HR &amp; IT SUPPORT</div>
      </div>
    </div>
    <div class="connor-nav-right">
      <span class="connor-mode-pill"><span class="connor-mode-dot" aria-hidden="true"></span>DEMO WORKSPACE</span>
      <button id="connor-theme-toggle" type="button" aria-label="Toggle appearance" title="Toggle appearance">◐</button>
    </div>
  </header>
  <section class="connor-intro">
    <div class="connor-intro-copy">
      <div class="connor-eyebrow">WORKPLACE SUPPORT</div>
      <h1 class="connor-wordmark">Workplace support, in one place.</h1>
      <div class="connor-acronym">CONNOR · Conversational Operations Navigator for Needs, Onboarding &amp; Resolution</div>
      <p class="connor-tagline">Ask about policies, employee services, or IT support. See the sources behind policy answers.</p>
    </div>
    <aside class="connor-intro-aside" aria-label="What you can do">
      <div class="connor-aside-heading">What you can do</div>
      <div class="connor-pillar"><span class="connor-pillar-name">Policy</span><span class="connor-pillar-desc">Find answers in the workplace documents available to this demo.</span></div>
      <div class="connor-pillar"><span class="connor-pillar-name">Employee services</span><span class="connor-pillar-desc">Check the leave balance and equipment assigned to your demo account.</span></div>
      <div class="connor-pillar"><span class="connor-pillar-name">IT support</span><span class="connor-pillar-desc">Understand IT processes and create a helpdesk ticket.</span></div>
    </aside>
  </section>
</div>"""
        )
        with gr.Tabs():
            with gr.Tab("Ask CONNOR"):
                with gr.Column(elem_classes=["connor-panel", "connor-chat-panel"]):
                    chatbot = gr.Chatbot(
                        type="messages",
                        height=520,
                        show_label=False,
                        value=[{"role": "assistant", "content": CONNOR_INTRO}],
                        elem_classes=["connor-chatbot"],
                        placeholder="<strong>Start with a question</strong><br>Try annual leave, your leave balance, or assigned IT assets.",
                    )
                    with gr.Row(elem_classes=["connor-compose-row"]):
                        message = gr.Textbox(
                            label="Message CONNOR",
                            placeholder="How do I request annual leave?",
                            lines=2,
                            scale=8,
                            elem_classes=["connor-composer"],
                            container=True,
                        )
                        send = gr.Button("Send", variant="primary", scale=1, elem_classes=["connor-primary"])
                    with gr.Row(elem_classes=["connor-examples"]):
                        gr.Markdown("Try asking: **How do I request annual leave?** · **What is my remaining leave balance?** · **What IT assets are assigned to me?**")
                    if self.voice_enabled:
                        with gr.Row(elem_classes=["connor-intro-bar"]):
                            intro_play = gr.Button("Play introduction", elem_id="connor-intro-play")
                            intro_note = gr.HTML("Press Play introduction to hear Connor introduce himself.", elem_id="connor-intro-note")
                        intro_audio = gr.Audio(
                            label="Spoken introduction",
                            type="filepath",
                            format="wav",
                            autoplay=True,
                            interactive=False,
                            elem_id="connor-intro-audio",
                        )
                    conversation_meta = gr.HTML(
                        value='<div class="connor-empty-source">Sources and agent activity will appear after a response.</div>',
                        elem_id="conversation_meta",
                    )
                    with gr.Accordion("How CONNOR works", open=False):
                        gr.Markdown(HELP_TEXT)
                    with gr.Accordion("Advanced response details", open=False):
                        details = gr.JSON(label="API metadata")
                    if self.voice_enabled:
                        intro_play.click(self._play_introduction, inputs=None, outputs=[intro_audio, intro_note])
                    chat_outputs = [chatbot, message, conversation_meta, details]
                    send.click(self._thinking_status, inputs=None, outputs=[conversation_meta], queue=False).then(
                        self.chat_turn, inputs=[message, chatbot], outputs=chat_outputs,
                        concurrency_limit=1, concurrency_id="connor-chat")
                    message.submit(self._thinking_status, inputs=None, outputs=[conversation_meta], queue=False).then(
                        self.chat_turn, inputs=[message, chatbot], outputs=chat_outputs,
                        concurrency_limit=1, concurrency_id="connor-chat")
            if self.voice_enabled:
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
        return (
            '<section class="connor-shell"><div class="connor-panel"><div class="connor-voice-card">'
            '<div class="connor-voice-top"><div>'
            '<div class="connor-voice-label">Hands-free conversation</div>'
            '<div class="connor-caution">Press Start voice session to hear Connor introduce himself, then speak naturally. '
            'Audio stays on the local speech path; recognized text goes through CONNOR\'s guarded policy and tool flow. '
            'While Connor speaks, keep talking to interrupt the reply (barge-in): playback stops and your new question '
            'is processed immediately. An echo gate plus a server-side check keep Connor\'s own voice from being taken '
            'as your words.</div>'
            '</div>'
            '<div id="connor-voice-status" class="connor-voice-status" data-state="idle" role="status" aria-live="polite">Idle · start when you are</div>'
            '</div>'
            '<canvas id="connor-voice-wave" class="connor-wave" aria-label="Live microphone and CONNOR output waveform"></canvas>'
            '<div class="connor-voice-actions">'
            '<button id="connor-voice-start" type="button">Start voice session</button>'
            '<button id="connor-voice-stop" type="button" disabled>Stop playback</button>'
            '<button id="connor-voice-end" type="button" disabled>End session</button>'
            '<button id="connor-replay" type="button" hidden>▶ Play reply once</button>'
            '</div>'
            '<div class="connor-state-legend">States: Idle · Listening (you) · Processing · Speaking (CONNOR) · Error</div>'
            '<div id="connor-voice-log" class="connor-voice-log" aria-live="polite"></div>'
            '<div class="connor-caution">Allow microphone access when prompted. Pause naturally at the end of each sentence; '
            'CONNOR responds and then listens again automatically. If a recording cannot be understood, your session stays open '
            'and listening resumes. To interrupt a reply, simply speak over it or press Stop playback. '
            'Use End session to close the conversation and release your microphone.</div>'
            '</div></div></section>'
        )

    def _synthesize_intro_wav(self) -> tuple[bytes | None, str]:
        """Synthesize and cache CONNOR_INTRO WAV bytes through the local /api/tts endpoint."""
        with self._intro_lock:
            if self._intro_wav_bytes is not None:
                return self._intro_wav_bytes, ""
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
            with self._intro_lock:
                self._intro_wav_bytes = audio
            return audio, ""
        except requests.RequestException:
            return None, "CONNOR's local API is unavailable. Check service startup and API_PORT. The full introduction is in the chat above."
        except (ValueError, TypeError, OSError, wave.Error) as exc:
            return None, f"The introduction audio was invalid: {exc}. The full text is in the chat above."

    def _install_voice_routes(self, live_app: Any | None = None):
        app = live_app or getattr(self.blocks, "app", None)
        if app is None or not hasattr(app, "add_api_route"):
            return
        from fastapi import Request, HTTPException
        from fastapi.responses import JSONResponse
        from notebooks.voice_sessions import (
            VoiceSessionStore,
            MAX_RAW_AUDIO_BYTES,
            RecoverableVoiceError,
            SessionExpiredError,
            classify_voice_error,
        )

        if self._voice_routes_app is app:
            return
        if self.voice_store is not None:
            self.voice_store.close()
        self.voice_store = VoiceSessionStore(turn_handler=self._voice_turn, confirm_handler=self._voice_confirm)
        self._voice_routes_app = app

        async def voice_health():
            routes = [getattr(route, "path", "") for route in app.routes]
            ready = all(path in routes for path in ("/connor-voice/session", "/connor-voice/turn", "/connor-voice/confirm", "/connor-voice/intro"))
            print(f"[CONNOR voice] health ready={ready} session_count={self.voice_store.session_count()}", flush=True)
            return JSONResponse({"ready": ready, "route": "/connor-voice/session", "transport": "same-origin", "sessions": self.voice_store.session_count()}, status_code=200 if ready else 503)

        async def create_session():
            print("[CONNOR voice] session create request", flush=True)
            try:
                sid = self.voice_store.create()
                return JSONResponse({"session_id": sid, "intro_text": CONNOR_INTRO})
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from None

        async def voice_intro(request: Request):
            sid = ""
            try:
                body = await request.json()
                if isinstance(body, dict):
                    sid = str(body.get("session_id") or "")
            except (ValueError, TypeError):
                sid = ""
            seeded = False
            if sid:
                try:
                    seeded = self.voice_store.seed_intro(sid, CONNOR_INTRO)
                except SessionExpiredError as exc:
                    return JSONResponse({"detail": str(exc), "error_code": "session_expired", "recoverable": False}, status_code=410)
            audio, err = await __import__("starlette.concurrency", fromlist=["run_in_threadpool"]).run_in_threadpool(
                self._synthesize_intro_wav
            )
            if audio is None:
                return JSONResponse({"intro_text": CONNOR_INTRO, "seeded": seeded, "detail": err, "audio_base64": "", "audio_mime_type": ""}, status_code=503)
            return JSONResponse({
                "intro_text": CONNOR_INTRO,
                "seeded": seeded,
                "audio_base64": base64.b64encode(audio).decode("ascii"),
                "audio_mime_type": "audio/wav",
            })

        async def end_session(session_id: str):
            return JSONResponse({"ended": self.voice_store.end(session_id)})

        async def voice_turn(request: Request):
            chunks = []
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_RAW_AUDIO_BYTES:
                    return JSONResponse(
                        {"detail": "That recording was too large. Please try a shorter question.", "error_code": "too_long", "recoverable": True},
                        status_code=413,
                    )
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
            except SessionExpiredError as exc:
                return JSONResponse({"detail": str(exc), "error_code": "session_expired", "recoverable": False}, status_code=410)
            except RecoverableVoiceError as exc:
                code, _rec, friendly = classify_voice_error(str(exc))
                effective_code = exc.error_code or code
                return JSONResponse({"detail": friendly, "error_code": effective_code, "recoverable": True}, status_code=422)
            except ValueError as exc:
                code, recoverable, friendly = classify_voice_error(str(exc))
                return JSONResponse({"detail": friendly, "error_code": code, "recoverable": recoverable}, status_code=422 if recoverable else 410)
            except (RuntimeError, TypeError) as exc:
                return JSONResponse({"detail": str(exc), "error_code": "server_error", "recoverable": True}, status_code=503)

        async def voice_confirm(request: Request):
            try:
                body = await request.json()
            except (ValueError, TypeError):
                return JSONResponse({"detail": "Confirmation payload is invalid.", "error_code": "invalid_payload", "recoverable": True}, status_code=422)
            if not isinstance(body, dict):
                return JSONResponse({"detail": "Confirmation payload is invalid.", "error_code": "invalid_payload", "recoverable": True}, status_code=422)
            sid = str(body.get("session_id") or "")
            transcript = body.get("transcript")
            try:
                result = await __import__("starlette.concurrency", fromlist=["run_in_threadpool"]).run_in_threadpool(
                    self.voice_store.confirm, sid, transcript if isinstance(transcript, str) else ""
                )
                return JSONResponse(result)
            except SessionExpiredError as exc:
                return JSONResponse({"detail": str(exc), "error_code": "session_expired", "recoverable": False}, status_code=410)
            except ValueError as exc:
                return JSONResponse({"detail": str(exc), "error_code": "invalid_transcript", "recoverable": True}, status_code=422)
            except RuntimeError as exc:
                return JSONResponse({"detail": str(exc), "error_code": "server_error", "recoverable": True}, status_code=503)

        app.add_api_route("/connor-voice/health", voice_health, methods=["GET"], include_in_schema=False)
        app.add_api_route("/connor-voice/session", create_session, methods=["POST"], include_in_schema=False)
        app.add_api_route("/connor-voice/intro", voice_intro, methods=["POST"], include_in_schema=False)
        app.add_api_route("/connor-voice/session/{session_id}", end_session, methods=["DELETE"], include_in_schema=False)
        app.add_api_route("/connor-voice/turn", voice_turn, methods=["POST"], include_in_schema=False)
        app.add_api_route("/connor-voice/confirm", voice_confirm, methods=["POST"], include_in_schema=False)
        print("[CONNOR voice] routes registered: GET /connor-voice/health, POST /connor-voice/session, POST /connor-voice/intro, DELETE /connor-voice/session/{session_id}, POST /connor-voice/turn, POST /connor-voice/confirm", flush=True)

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
        return ('<div class="connor-empty-source connor-thinking">CONNOR is thinking: '
                'retrieving policy evidence and composing a grounded answer...</div>')

    def chat_turn(self, question: str | None, history: Any):
        if not isinstance(question, str) or not question.strip():
            return history or [], "", '<div class="connor-empty-source">Enter a question to start.</div>', {}
        prompt = question.strip()
        current = [dict(item) for item in history if isinstance(item, dict) and item.get("role") in {"user", "assistant"}] if isinstance(history, list) else []
        key = (prompt, len(current))
        now = time.monotonic()
        with self._chat_lock:
            self._chat_inflight = {k: t for k, t in self._chat_inflight.items() if now - t < 300}
            self._chat_recent = {k: t for k, t in self._chat_recent.items() if now - t < 4}
            if self._chat_inflight or key in self._chat_recent:
                status_html = ('<div class="connor-empty-source">Still processing your previous message: '
                               'one request at a time.</div>')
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
            answer = "CONNOR's local API is unavailable. Check that the helpdesk services are running, then try again."
            return self._append_history(transcript, "assistant", answer), "", _metadata_html({"route": "unavailable", "refusal": False, "tools": [], "citations": []}), {"error": answer}
        except (ValueError, TypeError) as exc:
            answer = f"The helpdesk returned an invalid response: {exc}"
            return self._append_history(transcript, "assistant", answer), "", _metadata_html({"route": "error", "refusal": False, "tools": [], "citations": []}), {"error": answer}

    def _voice_turn(self, raw: bytes, mime_type: str, turn_id: str, context: list[dict[str, str]]) -> dict:
        from notebooks.voice_sessions import RecoverableVoiceError, classify_voice_error

        ext = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".mp4", "audio/mpeg": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav"}.get(mime_type, ".bin")
        response = self._post("/api/voice", files={"file": (f"turn-{turn_id}{ext}", raw, mime_type)}, data={"context_json": json.dumps(context[-6:])})
        if not response.ok:
            status_code = getattr(response, "status_code", 500)
            error_text = self._error(response)
            if status_code in (400, 415, 422):
                code, _rec, _friendly = classify_voice_error(error_text)
                raise RecoverableVoiceError(error_text, code)
            raise RuntimeError(error_text)
        result = response.json()
        if isinstance(result, dict) and result.get("needs_confirmation"):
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
        """Run an explicitly confirmed transcript through the text path, with spoken reply."""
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
            audio_b64 = ""
        return {
            **result,
            "transcript": transcript,
            "audio_base64": audio_b64,
            "audio_mime_type": "audio/wav" if audio_b64 else "",
        }

    def _play_introduction(self):
        """Synthesize the session introduction through the local /api/tts route."""
        audio, err = self._synthesize_intro_wav()
        if audio is None:
            return None, err
        path = Path(self._audio_temp.name) / "introduction.wav"
        path.write_bytes(audio)
        return str(path), "Introduction ready. Press play if the browser did not start it automatically."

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
            return "CONNOR's local API is unavailable. Check service startup and API_PORT.", "", {}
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
        launch_kwargs = {
            "inline": True, "share": True, "server_name": "0.0.0.0", "server_port": port,
            "prevent_thread_lock": True, "show_error": True, "debug": True, "quiet": False,
            "show_api": False,
        }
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

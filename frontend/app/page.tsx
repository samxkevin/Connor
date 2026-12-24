'use client';
import { useEffect, useRef, useState } from 'react';
import { requestConnor, type ConnorResult } from '../lib/api';

function SourceList({ citations }: { citations: ConnorResult['citations'] }) {
  if (!citations.length) return null;
  return <section className="citations" aria-label="Policy sources"><b>Sources</b>{citations.map(source => <div className="source" key={`${source.source_path}-${source.section}-${source.title}`}><span aria-hidden="true">▤</span><span><strong>{source.title}</strong><small>{source.section} · {source.source_path || 'Policy source'}</small></span></div>)}</section>;
}
function AnswerCard({ result, audioUrl }: { result: ConnorResult; audioUrl: string | null }) {
  return <article className={`response ${result.refusal ? 'refusal' : ''}`} aria-live="polite"><div className="meta"><span>{result.route.toUpperCase()}</span>{result.tools.map(tool => <span className="tool" key={tool}>{tool.replaceAll('_', ' ')}</span>)}</div><p>{result.answer}</p>{result.transcript && <p className="transcript"><b>Recognized:</b> {result.transcript}</p>}<SourceList citations={result.citations}/>{audioUrl && <audio controls preload="none" src={audioUrl} aria-label="Connor spoken answer"><track kind="captions" srcLang="en" label="Answer transcript" src={`data:text/vtt;charset=utf-8,${encodeURIComponent(`WEBVTT\n\n00:00:00.000 --> 00:01:00.000\n${result.answer}`)}`} default/></audio>}</article>;
}
export default function Home() {
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState<ConnorResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [recording, setRecording] = useState(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const mediaStream = useRef<MediaStream | null>(null);
  const recordingTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const chunks = useRef<Blob[]>([]);
  const busyRef = useRef(false);
  useEffect(() => () => {
    if (recordingTimer.current) clearTimeout(recordingTimer.current);
    if (recorder.current && recorder.current.state !== 'inactive') { recorder.current.onstop = null; recorder.current.stop(); }
mediaStream.current?.getTracks().forEach(track => { track.stop(); });
  }, []);

  async function ask(text = question) {
    if (busyRef.current || !text.trim()) return;
    busyRef.current = true; setBusy(true); setError(''); setResult(null); setAudioUrl(null);
    try { setResult(await requestConnor('/api/ask', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({question:text.trim()}) })); }
    catch (e) { setError(e instanceof Error ? e.message : 'Helpdesk service unavailable'); }
    finally { busyRef.current = false; setBusy(false); }
  }
  async function sendAudio(blob: Blob) {
    if (!blob.size) { setError('No speech was recorded. Please try again.'); return; }
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true); setError(''); setResult(null); setAudioUrl(null);
    try {
      const form = new FormData(); form.append('file', new File([blob], 'question.webm', {type:blob.type || 'audio/webm'}));
      const data = await requestConnor('/api/voice', {method:'POST', body:form});
      if (typeof data.transcript !== 'string' || typeof data.audio_base64 !== 'string' || !/^[A-Za-z0-9+/]+=*$/.test(data.audio_base64)) throw new Error('Voice service returned invalid transcription or audio');
      setQuestion(data.transcript); setResult(data); setAudioUrl(`data:audio/mpeg;base64,${data.audio_base64}`);
    } catch (e) { setError(e instanceof Error ? e.message : 'Voice service unavailable'); }
    finally { busyRef.current = false; setBusy(false); }
  }
  async function toggleRecording() {
    if (recording) { if (recordingTimer.current) clearTimeout(recordingTimer.current); recorder.current?.stop(); setRecording(false); return; }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') { setError('Audio recording is not supported by this browser.'); return; }
    setError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({audio:true}); mediaStream.current = stream;
      const supported = ['audio/webm;codecs=opus','audio/webm','audio/mp4'].find(type => MediaRecorder.isTypeSupported(type));
      const mediaRecorder = new MediaRecorder(stream, supported ? {mimeType:supported} : undefined);
      recorder.current = mediaRecorder; chunks.current = [];
      mediaRecorder.ondataavailable = event => { if (event.data.size) chunks.current.push(event.data); };
      mediaRecorder.onerror = () => { stream.getTracks().forEach(track => { track.stop(); }); setRecording(false); setError('Microphone recording failed. Please try again.'); };
      mediaRecorder.onstop = () => { if (recordingTimer.current) clearTimeout(recordingTimer.current); stream.getTracks().forEach(track => { track.stop(); }); mediaStream.current = null; void sendAudio(new Blob(chunks.current, {type:mediaRecorder.mimeType || 'audio/webm'})); };
      mediaRecorder.start(); setRecording(true);
      recordingTimer.current = setTimeout(() => { if (mediaRecorder.state !== 'inactive') { mediaRecorder.stop(); setRecording(false); } }, 60000);
    } catch { mediaStream.current?.getTracks().forEach(track => { track.stop(); }); setRecording(false); setError('Microphone permission was denied or recording is unavailable.'); }
  }
  const examples = ['How do I request annual leave?', 'How many leave days do I have left?', 'What should I do if my work laptop is lost?', 'Create a helpdesk ticket because my laptop is overheating.'];
  return <main className="shell">
    <header><div className="brand" aria-hidden="true">C<span>•</span></div><div><b>CONNOR</b><small>Conversational Operations Navigator</small></div><aside>DEMO · SYNTHETIC EMPLOYEE E102</aside></header>
    <section className="hero"><p className="hero-kicker">YOUR INTELLIGENT WORKPLACE COMPANION</p><h1>Workplace help,<br/><em>with clarity.</em></h1><p>Ask about people policies, IT support, or your employee services.</p></section>
    <section className="examples" aria-label="Example questions">{examples.map(item => <button type="button" key={item} disabled={busy} onClick={() => {setQuestion(item); void ask(item);}}>{item}<span aria-hidden="true">↗</span></button>)}</section>
    <section className="panel" aria-label="Ask Connor"><label htmlFor="question">Your question</label><textarea id="question" maxLength={2000} value={question} onChange={event => setQuestion(event.target.value)} placeholder="Ask a workplace question…" onKeyDown={event => {if (event.key === 'Enter' && !event.shiftKey) {event.preventDefault(); void ask();}}}/><div className="controls"><button className={`mic ${recording?'recording':''}`} type="button" disabled={busy} aria-pressed={recording} onClick={() => void toggleRecording()}>{recording ? '■ Stop recording' : '◉ Speak'}</button><small>{recording ? 'Recording… maximum 60 seconds; select Stop recording when finished.' : 'Voice is transcribed and follows the same safety checks.'}</small><button type="button" className="submit" disabled={busy || !question.trim() || recording} onClick={() => void ask()}>{busy ? 'Working…' : 'Ask Connor →'}</button></div></section>
    {error && <div role="alert" className="error">{error}</div>}{busy && <div role="status" className="loading">{recording ? 'Listening…' : 'Checking the right workplace sources…'}</div>}
    {result && <AnswerCard result={result} audioUrl={audioUrl}/>}
    <footer><span>CONNOR · WORKPLACE SUPPORT</span><span>Synthetic demonstration · Not employee authentication</span></footer>
  </main>;
}

"""Colab-friendly launcher; talks to the same FastAPI agent rather than duplicating logic."""
import os, requests, gradio as gr
API=os.getenv("CONNOR_API_URL","http://localhost:8000")
def ask(text,audio):
    if audio:
        with open(audio,"rb") as f: data=requests.post(API+"/api/voice",files={"file":f},timeout=120)
        if data.ok:
            r=data.json(); return r.get("transcript",""),r["answer"],r.get("audio_base64"),f"route={r.get('route')} tools={r.get('tools')}"
        return "",data.text,None,"Voice request failed"
    if not text:return "","Enter a question",None,""
    r=requests.post(API+"/api/ask",json={"question":text},timeout=120)
    if not r.ok:return text,r.text,None,"Request failed"
    j=r.json(); return text,j["answer"],None,f"route={j.get('route')} citations={j.get('citations')} tools={j.get('tools')}"
with gr.Blocks(title="CONNOR Helpdesk") as demo:
    gr.Markdown("# CONNOR · Your intelligent workplace companion\nSame backend, policy index, MCP server, and guardrails as the web application.")
    audio=gr.Audio(sources=["microphone"],type="filepath",label="Ask by voice")
    question=gr.Textbox(label="Or ask by text",placeholder="How do I request annual leave?")
    submit=gr.Button("Ask Connor")
    transcript=gr.Textbox(label="Transcription")
    answer=gr.Markdown(label="Answer")
    speech=gr.Audio(label="Spoken answer")
    details=gr.Textbox(label="Execution details")
    submit.click(ask,[question,audio],[transcript,answer,speech,details])
    gr.Examples(["How do I request annual leave?","How many leave days does E102 have left?","What should I do if my laptop is lost?"],inputs=question)
demo.launch(server_name="0.0.0.0")

import base64
import pytest
from fastapi.testclient import TestClient
from app.api import main as api
from app.agent.workflow import build_graph

client = TestClient(api.app)

def test_api_rejects_invalid_request_payloads():
    assert client.post('/api/ask', json={}).status_code == 422
    assert client.post('/api/ask', json={'question':'x' * 2001}).status_code == 422

def test_optional_demo_gate_is_not_employee_authentication(monkeypatch):
    monkeypatch.setattr(api.settings, 'demo_access_token', 'demo-secret')
    assert client.post('/api/ask', json={'question':'How do I request leave?'}).status_code == 401
    assert client.post('/api/ask',headers={'Authorization':'Bearer incorrect-token'},json={'question':'Tell me a pasta recipe'}).status_code == 401
    assert client.post('/api/voice').status_code == 401
    assert client.post('/api/voice',headers={'Authorization':'Bearer incorrect-token'}).status_code == 401
    response=client.post('/api/ask',headers={'Authorization':'Bearer demo-secret'},json={'question':'Tell me a pasta recipe'})
    assert response.status_code == 200 and response.json()['route'] == 'scope'

def test_per_ip_demo_request_limit(monkeypatch):
    api._request_times.clear()
    monkeypatch.setattr(api.settings, 'demo_access_token', None)
    monkeypatch.setattr(api.settings, 'demo_rate_limit_per_minute', 1)
    assert client.post('/api/ask',json={'question':'Tell me a pasta recipe'}).status_code == 200
    limited=client.post('/api/ask',json={'question':'Tell me another pasta recipe'})
    assert limited.status_code == 429 and limited.headers['retry-after']=='60'
    api._request_times.clear()

def test_readiness_fails_when_dependencies_are_unavailable(monkeypatch):
    response=client.get('/health/ready')
    assert response.status_code == 503
    assert client.get('/health/live').status_code == 200

def test_api_out_of_scope_response_uses_graph_and_schema():
    response=client.post('/api/ask',json={'question':'Tell me a pasta recipe'})
    assert response.status_code==200 and response.json()['route']=='scope' and response.json()['refusal'] is True

def test_api_client_cannot_override_fixed_employee_via_header(monkeypatch):
    called=[]
    graph=build_graph(mcp_call=lambda name,args: called.append((name,args)) or {'found':True,'leave_days':'12.5'})
    monkeypatch.setattr(api,'_graph',lambda:graph)
    response=client.post('/api/ask',headers={'X-Demo-Employee':'E103'},json={'question':'How many leave days do I have?','employee_id':'E103','user_id':'E103'})
    assert response.status_code==200 and '12.5' in response.json()['answer']
    assert called==[('get_my_leave_balance',{})]

def test_question_cannot_request_a_different_employee_even_with_spoofed_header(monkeypatch):
    called=[]
    monkeypatch.setattr(api,'_graph',lambda:build_graph(mcp_call=lambda *args:called.append(args)))
    response=client.post('/api/ask',headers={'X-Demo-Employee':'E102'},json={'question':'How many leave days does E103 have left?'})
    assert response.status_code==200 and response.json()['route']=='authorization' and not called

def test_cors_allows_configured_local_frontend_origin():
    response=client.options('/api/ask',headers={'Origin':'http://localhost:3000','Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'content-type'})
    assert response.status_code==200 and response.headers['access-control-allow-origin']=='http://localhost:3000'

def test_voice_rejects_unsupported_audio_type_before_provider_call(monkeypatch):
    monkeypatch.setattr(api.settings,'openai_api_key','test-only')
    response=client.post('/api/voice',files={'file':('q.bin',b'not audio','application/octet-stream')})
    assert response.status_code==415

def test_voice_rejects_empty_audio(monkeypatch):
    monkeypatch.setattr(api.settings,'openai_api_key','test-only')
    response=client.post('/api/voice',files={'file':('q.wav',b'','audio/wav')})
    assert response.status_code==400

def test_voice_request_size_is_rejected_before_multipart_parsing():
    response=client.post('/api/voice',headers={'Content-Length':str(api.MAX_AUDIO_BYTES+1024*1024+10),'Content-Type':'multipart/form-data; boundary=x'},content=b'--x--')
    assert response.status_code==413

def test_voice_transcription_failure_is_safe_and_explicit(monkeypatch):
    monkeypatch.setattr(api.settings,'openai_api_key','test-only')
    monkeypatch.setattr(api,'_transcribe_and_speak',lambda *args:(_ for _ in ()).throw(RuntimeError('private provider traceback')))
    response=client.post('/api/voice',files={'file':('q.wav',b'RIFFfake','audio/wav')})
    assert response.status_code==502 and 'private provider traceback' not in response.text

def test_tts_receives_only_redacted_answer(monkeypatch):
    import openai
    observed={}
    class Transcription:
        def create(self,**kwargs): return type('Transcript',(),{'text':'How do I ask HR?'})()
    class Speech:
        def create(self,**kwargs): observed['text']=kwargs['input']; return type('Audio',(),{'content':b'mp3-bytes'})()
    class Client:
        def __init__(self,**kwargs): self.audio=type('AudioAPI',(),{'transcriptions':Transcription(),'speech':Speech()})()
    monkeypatch.setattr(openai,'OpenAI',Client)
    monkeypatch.setattr(api.settings,'openai_api_key','test-only')
    monkeypatch.setattr(api,'ask',lambda body:api.AskResponse(answer='Contact jane@example.com for HR help.',citations=[],route='rag',refusal=False,tools=[]))
    transcript,result,audio=api._transcribe_and_speak(b'audio','audio/wav','question.wav')
    assert transcript=='How do I ask HR?' and audio==b'mp3-bytes'
    assert 'jane@example.com' not in observed['text'] and '[REDACTED EMAIL]' in observed['text']

def test_voice_response_redacts_transcript_and_answer(monkeypatch):
    monkeypatch.setattr(api.settings,'openai_api_key','test-only')
    result=api.AskResponse(answer='Safe answer [REDACTED EMAIL]',citations=[],route='rag',refusal=False,tools=[])
    monkeypatch.setattr(api,'_transcribe_and_speak',lambda *args:('contact jane@example.com',result,b'voice'))
    response=client.post('/api/voice',files={'file':('q.wav',b'RIFFfake','audio/wav')})
    assert response.status_code==200
    body=response.json()
    assert 'jane@example.com' not in body['transcript']
    assert 'jane@example.com' not in body['answer']
    assert base64.b64decode(body['audio_base64'])==b'voice'

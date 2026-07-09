"""Smoke test: can small local models summarize a long (~2.4k word) transcript at num_ctx=4096?
Single model resident at a time (ollama ps gate). Prints each summary so quality is judgeable."""
import json, os, sys, time, subprocess, urllib.request
sys.path.insert(0, os.path.dirname(__file__)); import englib
OLLAMA="http://localhost:11434/api/generate"
SUM_SYS=("You record what matters from a long source into a short memory note. Read the source and "
         "write ONE concise note of 2-4 sentences capturing the key facts, decisions and numbers. "
         "Output ONLY the note text, nothing else.")
MODELS=["qwen2.5:0.5b","gemma4:e2b","qwen2.5:3b","qwen2.5:7b"]

def ps_count():
    try: return len([l for l in subprocess.run(["ollama","ps"],capture_output=True,text=True).stdout.splitlines()[1:] if l.strip()])
    except Exception: return 0
def wait_empty(tries=90):
    for _ in range(tries):
        if ps_count()==0: return True
        time.sleep(2)
    print("!! VRAM not clear — abort"); sys.exit(1)
def ollama(model, prompt, num_ctx=4096, num_predict=220):
    body={"model":model,"prompt":prompt,"system":SUM_SYS,"keep_alive":"30s","stream":False,"think":False,
          "options":{"temperature":0.3,"num_ctx":num_ctx,"num_predict":num_predict}}
    req=urllib.request.Request(OLLAMA,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=300) as r:
        d=json.loads(r.read()); return d.get("response","").strip(), d.get("eval_count",0), d.get("eval_duration",1)

tr=englib.load("qmsum","transcripts.jsonl")[0]
src=tr["source_text"]; words=len(src.split())
print(f"source: {words} words (~{int(words*1.3)} tokens) | query: {tr['query']!r}")
print(f"HUMAN reference summary ({len(tr['human_note'].split())}w): {tr['human_note']}\n"+"="*70)
for m in MODELS:
    wait_empty()
    try:
        t0=time.time(); out,ec,ed=ollama(m, "Source:\n"+src); dt=time.time()-t0
        tps=ec/(ed/1e9) if ed else 0
        print(f"\n### {m}  ({dt:.0f}s, ~{tps:.0f} tok/s, {len(out.split())}w)\n{out if out else '  <EMPTY>'}")
    except Exception as e:
        print(f"\n### {m}  FAILED: {repr(e)[:160]}")
    subprocess.run(["ollama","stop",m],capture_output=True); wait_empty()
print("\n"+"="*70+"\nDONE — VRAM clear:", ps_count()==0)

"""Generation phase — dual-arm summarization notes + own-note recall queries, per dataset.

  python scripts/gen_engine.py <dataset> keypoints <extractor_model>   # once: neutral key-points
  python scripts/gen_engine.py <dataset> gen <model>                   # free+ctrl notes + recall

Arms (see 0004 Part 6): condition="free" (summarize the source in your voice — realistic, has
content-selection) and condition="ctrl" (write up the SHARED key-points in your voice — content
fixed, voice free). Recall queries are written from the model's OWN note, per arm.

Writes to corpus/<dataset>/: keypoints.jsonl, local_notes.jsonl, local_recall.jsonl
(rows carry condition ∈ {free,ctrl}). One model resident at a time is enforced by the driver.
CPU/GPU via Ollama; num_ctx sized to the input, single model.
"""
import json, os, sys, time, urllib.request, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); import englib
OLLAMA = "http://localhost:11434/api/generate"

KEYPOINT_SYS = ("Extract the key factual points from the text as a terse bulleted list — the entities, "
                "numbers, names, claims and decisions that matter. One point per line, starting with '- '. "
                "No prose, no preamble, no opinions. Be complete but terse.")
SUM_SYS  = ("You record what matters into a short memory note. Read the source and write ONE concise note "
            "of 2-4 sentences (~50 words) capturing the key facts in your own words. Output ONLY the note.")
CTRL_SYS = ("Write the following key points up as ONE concise memory note of 2-4 sentences (~50 words), in "
            "your own words, covering all of them. Output ONLY the note.")
RECALL_SYS = ("This is a note you wrote earlier in your memory. Later you want to recall it. Write ONE short, "
              "realistic search query you would fire to find THIS note again — a query, not a summary, do not "
              "restate it. Output ONLY the query text.")

def ollama(model, prompt, system, num_ctx, num_predict, temperature=0.3, timeout=300):
    # POWER THROTTLE (fragile AMD card w/o Adrenalin — avoid transient spikes tripping PSU OCP):
    #   NUM_GPU=<n> offloads only n layers to GPU (rest CPU) -> smaller compute burst per token/prefill
    #   THROTTLE=<s> sleeps between calls -> idle gap lets power transients settle
    opts={"temperature":temperature,"num_ctx":num_ctx,"num_predict":num_predict}
    ng=os.environ.get("NUM_GPU")
    if ng: opts["num_gpu"]=int(ng)
    nb=os.environ.get("NUM_BATCH")            # prefill chunk size — the real lever for long-input power spikes
    if nb: opts["num_batch"]=int(nb)          # default 512; lower (e.g. 128) => smaller prefill burst => lower peak W
    body={"model":model,"prompt":prompt,"system":system,"keep_alive":"10m","stream":False,"think":False,"options":opts}
    def call(b):
        req=urllib.request.Request(OLLAMA,data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read()).get("response","").strip()
    try: out=call(body)
    except urllib.error.HTTPError:
        body.pop("think",None); out=call(body)
    thr=float(os.environ.get("THROTTLE","0"))
    if thr: time.sleep(thr)
    return out

def _load(root,f): return englib.jl(os.path.join(root,f))
def _append(path,rows):
    with open(path,"a",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")

def phase_keypoints(dataset, model):
    root=englib.corpus_root(dataset); outp=os.path.join(root,"keypoints.jsonl")
    src=_load(root,"sources.jsonl"); done={r["fact_id"] for r in _load(root,"keypoints.jsonl")}
    todo=[s for s in src if s["fact_id"] not in done]
    if os.environ.get("GEN_LIMIT"): todo=todo[:int(os.environ["GEN_LIMIT"])]
    print(f"keypoints via {model}: {len(todo)} to do ({len(done)} done)")
    lock=threading.Lock(); n=[0]; t0=time.time()
    def work(s):
        kp=ollama(model,"Text:\n"+s["source_text"],KEYPOINT_SYS,num_ctx=2048,num_predict=350)
        if not kp.strip(): print(f"  ! {s['fact_id']} empty kp"); return
        with lock:
            _append(outp,[{"fact_id":s["fact_id"],"extractor":model,"key_points":kp.strip()}]); n[0]+=1
            if n[0]%20==0: print(f"  {n[0]}/{len(todo)} ({(time.time()-t0)/n[0]:.1f}s/it)")
    with ThreadPoolExecutor(max_workers=int(os.environ.get("GEN_WORKERS","2"))) as ex: list(ex.map(work,todo))
    print(f"DONE keypoints +{n[0]} -> keypoints.jsonl")

def phase_gen(dataset, model):
    root=englib.corpus_root(dataset)
    src={s["fact_id"]:s for s in _load(root,"sources.jsonl")}
    kp={r["fact_id"]:r["key_points"] for r in _load(root,"keypoints.jsonl")}
    if not kp: sys.exit("no keypoints.jsonl — run `keypoints` first")
    notes_p=os.path.join(root,"local_notes.jsonl"); rec_p=os.path.join(root,"local_recall.jsonl")
    done_notes={(r["fact_id"],r["author"],r["condition"]) for r in _load(root,"local_notes.jsonl")}
    done_rec  ={(r["fact_id"],r["author"],r["condition"]) for r in _load(root,"local_recall.jsonl")}
    def clean(t): return t.strip().strip('"')
    def clean_q(t): return t.strip().strip('"').split("\n")[0].strip()
    ids=[fid for fid in src if fid in kp]
    if os.environ.get("GEN_LIMIT"): ids=ids[:int(os.environ["GEN_LIMIT"])]
    lock=threading.Lock(); n=[0]; t0=time.time()
    def work(fid):
        s=src[fid]
        for cond in ("free","ctrl"):
            if (fid,model,cond) not in done_notes:
                if cond=="free": note=clean(ollama(model,"Source:\n"+s["source_text"],SUM_SYS,num_ctx=2048,num_predict=140))
                else:            note=clean(ollama(model,"Key points:\n"+kp[fid],CTRL_SYS,num_ctx=2048,num_predict=140))
                if not note: print(f"  ! {fid} {cond} empty note"); continue
                with lock: _append(notes_p,[{"fact_id":fid,"author":model,"model_id":model,"condition":cond,"text":note}])
            else:
                note=next((r["text"] for r in _load(root,"local_notes.jsonl") if r["fact_id"]==fid and r["author"]==model and r["condition"]==cond),"")
            if note and (fid,model,cond) not in done_rec:
                q=clean_q(ollama(model,"Note:\n"+note,RECALL_SYS,num_ctx=2048,num_predict=60))
                if q:
                    with lock: _append(rec_p,[{"fact_id":fid,"author":model,"model_id":model,"condition":cond,"text":q}])
        with lock:
            n[0]+=1
            if n[0]%20==0: print(f"  {model}: {n[0]}/{len(ids)} ({(time.time()-t0)/n[0]:.1f}s/it)")
    with ThreadPoolExecutor(max_workers=int(os.environ.get("GEN_WORKERS","2"))) as ex: list(ex.map(work,ids))
    print(f"DONE gen {model}: {n[0]} facts x (free+ctrl) -> local_notes/local_recall")

if __name__=="__main__":
    if len(sys.argv)<4: sys.exit("usage: gen_engine.py <dataset> keypoints|gen <model>")
    dataset,phase,model=sys.argv[1],sys.argv[2],sys.argv[3]; os.environ["DATASET"]=dataset
    if phase=="keypoints": phase_keypoints(dataset,model)
    elif phase=="gen":     phase_gen(dataset,model)
    else: sys.exit(f"unknown phase {phase}")

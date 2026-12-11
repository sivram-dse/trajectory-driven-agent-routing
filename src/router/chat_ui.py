"""Local browser chat window for the routing demo (standard library only).

  python scripts/chat_ui.py          ->  http://127.0.0.1:8000

Same code path as the terminal demo (serve.py): features -> router decision -> run ONLY the chosen
workflow, with the live trace streamed to the page. Bound to localhost; one request at a time.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

from .bundle import Bundle
from .config import Config
from .data import Paragraph
from .llm import MockLLM, OllamaClient
from .outcomes import WF
from .serve import decide, ensure_ollama, make_task, run_live

MAX_QUERY = 500


def _prov(b) -> str:
    from .integrity import provenance_summary
    return provenance_summary(b.provenance)


def _label(source: str) -> str:
    from .integrity import display_label
    return display_label(source)


class App:
    def __init__(self, bundle: Optional[Bundle], corpus: List[Paragraph], nlp, cfg: Config, log_path: Optional[Path] = None):
        self.bundle, self.corpus, self.nlp, self.cfg, self.log_path = bundle, corpus, nlp, cfg, log_path
        self.lock = threading.Lock()   # one query at a time: the model runs on a single CPU

    def info(self) -> dict:
        b = self.bundle
        return {"router": None if b is None else {"source": b.source, "W": b.w, "lambda": b.lam, "mu": b.mu,
                                                  "label": _label(b.source), "provenance": _prov(b), "model": (b.provenance or {}).get("model", "unknown"), "train_tasks": b.n_train_tasks, "min_history": b.min_history},
                "model": self.cfg.model, "corpus": [p.title for p in self.corpus],
                "examples": ["Who designed the Sydney Opera House?",
                             "Which was completed first, the Eiffel Tower or the Statue of Liberty?",
                             "In what year was the sculptor of the Statue of Liberty born?"]}

    def get_llm(self, mode: str):
        if mode == "mock":
            return MockLLM()
        try:
            ensure_ollama(self.cfg)
        except SystemExit as e:
            raise RuntimeError(str(e))
        return OllamaClient(self.cfg.model, self.cfg.ollama_url, self.cfg.timeout_s, self.cfg.seed, self.cfg.temperature)

    def ask(self, req: dict, emit) -> None:
        """Run one query, calling emit(event_dict) as results become available."""
        query = str(req.get("query", "")).strip()
        if not query or len(query) > MAX_QUERY:
            emit({"type": "error", "message": f"Enter a question of 1-{MAX_QUERY} characters."})
            return
        mode = "mock" if req.get("llm") == "mock" else "ollama"
        try:
            llm = self.get_llm(mode)
        except RuntimeError as e:
            emit({"type": "error", "message": str(e)})
            return
        task = make_task(query, self.corpus)
        d = decide(task, self.bundle, self.nlp, bool(req.get("cold_start")))
        emit({"type": "decision", "decision": asdict(d), "workflows": list(WF), "llm": mode})
        r = run_live(d.choice, task, llm, self.cfg, sink=lambda line: emit({"type": "trace", "line": line}))
        emit({"type": "result", "result": r})
        others = {}
        if req.get("compare_all"):
            for wf in WF:
                if wf != d.choice:
                    others[wf] = run_live(wf, task, llm, self.cfg)
                    emit({"type": "other", "result": others[wf]})
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"query": query, "llm": mode, "choice": d.choice, "made_by": d.made_by,
                                    "result": r, "others": others}, ensure_ascii=False) + "\n")
        emit({"type": "done"})


def make_server(app: App, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._send(200, json.dumps(app.info()).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._send(400, b'{"error":"bad request"}', "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            try:
                with app.lock:
                    app.ask(req, emit)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001
                try:
                    emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
                except Exception:
                    pass
    return ThreadingHTTPServer((host, port), H)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Workflow Router Demo</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0b1626;--panel:#12233a;--panel2:#182d49;--line:#2a4466;--txt:#e6edf5;--mute:#9fb3c8;--gold:#f3d88a;--blue:#0c4f86;--red:#e0627f;--green:#7bd1a0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.5 Segoe UI,Arial,sans-serif;display:flex;flex-direction:column;height:100vh}
header{padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
header h1{margin:0;font-size:18px;color:var(--gold)}header .sub{color:var(--mute);font-size:13px}
.banner{margin:8px 20px 0;padding:8px 12px;border-left:4px solid var(--gold);background:var(--panel2);font-size:13px;color:var(--mute)}
.banner.warn{border-color:var(--red)}
#chat{flex:1;overflow:auto;padding:16px 20px}
.msg{max-width:860px;margin:0 0 14px}.user{margin-left:auto;background:var(--blue);padding:10px 14px;border-radius:14px 14px 2px 14px;width:fit-content;max-width:80%}
.bot{background:var(--panel);border:1px solid var(--line);padding:12px 14px;border-radius:14px 14px 14px 2px}
.ans{font-size:16px;font-weight:600}.chip{display:inline-block;padding:1px 9px;border-radius:10px;background:var(--gold);color:#102a43;font-weight:700;font-size:12px;margin-right:6px}
.meta{color:var(--mute);font-size:12px;margin-top:4px}
details{margin-top:8px;border:1px solid var(--line);border-radius:8px;background:var(--panel2)}summary{cursor:pointer;padding:6px 10px;color:var(--gold);font-size:13px}
.inner{padding:6px 12px 10px;font-size:13px}table{border-collapse:collapse;width:100%}th,td{padding:3px 8px;text-align:right;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
tr.sel td{background:#1f3b5e;color:var(--gold);font-weight:700}pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.45 Consolas,monospace;color:#c9d6e4}
.dots::after{content:"";animation:d 1.2s steps(4) infinite}@keyframes d{0%{content:""}25%{content:"."}50%{content:".."}75%{content:"..."}}
.err{color:var(--red)}
footer{border-top:1px solid var(--line);background:var(--panel);padding:10px 20px}
.opts{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mute);margin-bottom:8px;align-items:center}
.opts select,.opts input{accent-color:var(--gold)}select{background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:2px 6px}
.row{display:flex;gap:8px}input[type=text]{flex:1;background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:10px 12px;font-size:15px}
button{background:var(--gold);color:#102a43;border:0;border-radius:8px;padding:0 18px;font-weight:700;cursor:pointer}button:disabled{opacity:.5;cursor:default}
.ex{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 8px}.ex span{cursor:pointer;font-size:12px;padding:3px 10px;border:1px solid var(--line);border-radius:12px;color:var(--mute)}.ex span:hover{color:var(--gold);border-color:var(--gold)}
</style></head><body>
<header><h1>Workflow Router Demo</h1><div class="sub">Chooses one of three workflows (P1 direct, P2 planner-executor, P3 + verifier) for each question, then runs only that one.</div></header>
<div id="banners"></div><div id="chat"></div>
<footer><div class="ex" id="ex"></div>
<div class="opts">
<label>Model <select id="llm"><option value="ollama">Ollama (real model)</option><option value="mock">Mock (dry run, placeholder answers)</option></select></label>
<label><input type="checkbox" id="cold"> No history yet (cold start)</label>
<label><input type="checkbox" id="cmp"> Also run the other two paths (demo only)</label></div>
<div class="row"><input type="text" id="q" placeholder="Ask a question about the demo paragraphs..." maxlength="500"><button id="go">Ask</button></div></footer>
<script>
const $=id=>document.getElementById(id);const chat=$("chat");
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e}
function banner(t,w){const b=el("div","banner"+(w?" warn":""),t);$("banners").appendChild(b)}
fetch("/api/info").then(r=>r.json()).then(i=>{
 if(!i.router)banner("No trained router found: every query defaults to P1. Run: python scripts/train_router.py",true);
 else{banner(`[${i.router.label}] Router trained on ${i.router.train_tasks} ${i.router.source.toUpperCase()} tasks, model ${i.router.model}; provenance: ${i.router.provenance}. History window W=${i.router.W}, lambda=${i.router.lambda}, mu=${i.router.mu}.`+(i.router.source==="synthetic"?" Synthetic data: this demonstrates the mechanism, not a result.":""),i.router.source==="synthetic")}
 banner(`LLM: ${i.model} via Ollama. Mock mode uses placeholder answers and is not a language model. Paragraphs searched: ${i.corpus.length}.`);
 i.examples.forEach(x=>{const s=el("span","",x);s.onclick=()=>{$("q").value=x;$("q").focus()};$("ex").appendChild(s)})});
function scroll(){chat.scrollTop=chat.scrollHeight}
function fmt(v){return typeof v==="number"?(Math.round(v*100)/100):v}
async function ask(){
 const q=$("q").value.trim();if(!q)return;$("q").value="";$("go").disabled=true;
 chat.appendChild(el("div","msg user",q));
 const bot=el("div","msg bot");const ans=el("div","ans");const meta=el("div","meta");
 const dd=el("details");dd.appendChild(el("summary","","Routing decision"));const di=el("div","inner");dd.appendChild(di);
 const td=el("details");td.open=true;td.appendChild(el("summary","","Execution trace"));const ti=el("div","inner");const pre=el("pre");ti.appendChild(pre);td.appendChild(ti);
 const st=el("div","meta dots","Routing");ans.appendChild(st);bot.append(ans,meta,dd,td);chat.appendChild(bot);scroll();
 let others=null;
 try{
  const resp=await fetch("/api/ask",{method:"POST",body:JSON.stringify({query:q,llm:$("llm").value,cold_start:$("cold").checked,compare_all:$("cmp").checked})});
  const rd=resp.body.getReader();const dec=new TextDecoder();let buf="";
  while(true){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
   let n;while((n=buf.indexOf("\n"))>=0){const line=buf.slice(0,n);buf=buf.slice(n+1);if(line.trim())handle(JSON.parse(line))}}
 }catch(e){ans.textContent="";ans.appendChild(el("span","err","Request failed: "+e))}
 $("go").disabled=false;$("q").focus();
 function handle(ev){
  if(ev.type==="error"){ans.textContent="";ans.appendChild(el("span","err",ev.message));td.remove();dd.remove()}
  else if(ev.type==="decision"){const d=ev.decision;st.textContent="Running "+d.choice+(ev.llm==="mock"?" (mock model)":"");
   const sel=el("div");sel.appendChild(el("div","",d.made_by+": "+d.reason));
   if(d.U){const t=el("table");const h=el("tr");["Workflow","Q-hat","C-hat","L-hat","Utility"].forEach(x=>h.appendChild(el("th","",x)));t.appendChild(h);
    ev.workflows.forEach((w,i)=>{const r=el("tr",w===d.choice?"sel":"");[w+(w===d.choice?"  <- selected":""),fmt(d.Q[i]),fmt(d.C[i]),fmt(d.L[i]),fmt(d.U[i])].forEach(x=>r.appendChild(el("td","",x)));t.appendChild(r)});
    sel.appendChild(el("div","meta","U = Q-hat - lambda*C-hat - mu*L-hat, lambda="+d.lam+", mu="+d.mu));sel.appendChild(t)}
   const f=Object.entries(d.task_features).filter(([k,v])=>v).map(([k,v])=>k+"="+fmt(v)).join(", ");
   sel.appendChild(el("div","meta","Question features: "+(f||"none")));
   sel.appendChild(el("div","meta","Tasks in history window: "+d.n_history));di.appendChild(sel);dd.open=true}
  else if(ev.type==="trace"){pre.textContent+=ev.line+"\n";scroll()}
  else if(ev.type==="result"){const r=ev.result;ans.textContent="";ans.appendChild(el("span","chip",r.workflow));ans.appendChild(document.createTextNode(r.answer||"(no answer: "+r.status+")"));
   meta.textContent=`status ${r.status} | ${r.latency_s}s | ${r.llm_calls} LLM calls | ${r.tool_calls} tool calls | ${r.tokens} tokens`+(r.workflow==="P3"?` | verifier ${r.verifier_verdict}, revised ${r.revised}`:"")+(r.status==="ok"?"":"");td.open=false}
  else if(ev.type==="other"){if(!others){others=el("details");others.open=true;others.appendChild(el("summary","","Other paths (demo only: a deployed router would not run these)"));others.appendChild(el("div","inner"));bot.appendChild(others)}
   const r=ev.result;others.lastChild.appendChild(el("div","",`${r.workflow}: ${r.answer||"(no answer: "+r.status+")"}  [${r.latency_s}s, ${r.tokens} tokens]`))}
  scroll()}}
$("go").onclick=ask;$("q").addEventListener("keydown",e=>{if(e.key==="Enter")ask()});
</script></body></html>"""

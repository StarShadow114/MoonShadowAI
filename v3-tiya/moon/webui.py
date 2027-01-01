# -*- coding: utf-8 -*-
"""网页 UI：本地标准库 HTTP 服务，绑定 127.0.0.1:3080（对齐 dsh web 的惯例）。

不引入 Flask/FastAPI/前端框架，不联网、不落云端；断网可跑，手机端也能承载。
形态借鉴 DeepSeek Harness 的轨迹视图：左侧会话轮次，右侧 Tool 面板显示
Step / 参数 / 结果 / 校验 / 耗时；再加插件组合树与系统提示词面板。
"""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from .engine import MoonShadowAI

HTML = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MoonShadowAI V3 Tiya · FatFishHarness</title>
<style>
:root{--bg:#0f1420;--panel:#161d2c;--line:#26324a;--fg:#e7edf7;--dim:#8b9ab5;--accent:#5ad1c5;--warn:#f0b36b}
*{box-sizing:border-box}body{margin:0;font:14px/1.6 -apple-system,system-ui,"PingFang SC",sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 18px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header b{color:var(--accent)}header small{color:var(--dim)}
.wrap{display:grid;grid-template-columns:200px minmax(0,1fr) 330px;height:calc(100vh - 53px)}
aside,section{border-right:1px solid var(--line);overflow:auto;padding:12px}
.side h3,.right h3{font-size:12px;color:var(--dim);letter-spacing:.08em;margin:6px 0 10px}
button,input,textarea{font:inherit;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px}
button{cursor:pointer}button:hover{border-color:var(--accent)}
.side input{width:100%;margin-bottom:8px}.side .item{padding:7px 9px;border-radius:8px;cursor:pointer;color:var(--dim)}
.side .item.on{background:#1d2b3d;color:var(--fg)}
#log{height:calc(100% - 92px);overflow:auto;padding:4px 2px}
.msg{margin:9px 0;padding:9px 12px;border-radius:10px;max-width:92%;white-space:pre-wrap;word-break:break-word}
.msg.me{background:#22364d;margin-left:auto}.msg.ai{background:var(--panel);border:1px solid var(--line)}
.meta{color:var(--dim);font-size:11px;margin-top:5px;white-space:normal}
.compose{display:flex;gap:8px;margin-top:10px}.compose input{flex:1}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}.tabs button{font-size:12px;padding:5px 9px}
.tabs button.on{border-color:var(--accent);color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:5px 6px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left}
th{color:var(--dim);font-weight:500}.tag{color:var(--accent)}.dim{color:var(--dim)}.warn{color:var(--warn)}
pre{white-space:pre-wrap;word-break:break-word;font-size:12px;color:var(--dim)}
@media(max-width:900px){.wrap{grid-template-columns:1fr;height:auto}aside,section{border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body>
<header><b>MoonShadowAI V3 Tiya</b><small>FatFishHarness · 本地运行 · <span id="ver"></span></small></header>
<div class="wrap">
  <aside class="side"><h3>会话 SESSIONS</h3><input id="sid" value="web"><button id="new" style="width:100%">新建会话</button>
    <div id="sessions" style="margin-top:10px"></div>
    <h3 style="margin-top:18px">快捷</h3><div class="item" onclick="quick('Who are you')">Who are you</div>
    <div class="item" onclick="quick('Explain how the index works')">Explain the index</div>
    <div class="item" onclick="quick('1GB是多少MB，再除以 4')">多步解题</div>
    <div class="item" onclick="quick('你好')">你好</div></aside>
  <section><div id="log"></div><div class="compose"><input id="q" placeholder="问我任何问题，或直接丢题算…"><button id="send">发送</button></div></section>
  <aside class="right"><h3>面板 PANELS</h3><div class="tabs" id="tabs"></div><div id="panel"></div></aside>
</div>
<script>
let turns=[], trace=[], last=null, tab='轨迹';
const $=s=>document.querySelector(s);
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function add(role,text,meta){turns.push({role,text,meta});const d=document.createElement('div');d.className='msg '+(role==='me'?'me':'ai');d.innerHTML=esc(text)+(meta?'<div class="meta">'+esc(meta)+'</div>':'');$('#log').appendChild(d);$('#log').scrollTop=$('#log').scrollHeight}
async function api(path,body){const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});return r.json()}
async function send(q){if(!q)return;add('me',q);$('#q').value='';const o=await api('/api/ask',{q,sid:$('#sid').value});last=o;trace=o.trace||[];add('ai',o.answer,`[${(o.tools||[]).join('→')||'无工具'}] · ${o.latency_ms}ms · ${o.dialog?.mode||''}`);render();refreshSessions()}
function quick(q){send(q)}
async function refresh(){const s=await api('/api/stats');$('#ver').textContent=`${s.effective_profile} · ${s.tools.length} 工具 · ${s.docs} 语料`;await refreshSessions();await renderTabs();render()}
async function refreshSessions(){const d=await api('/api/sessions');$('#sessions').innerHTML=(d.sessions||[]).map(x=>`<div class="item ${x===$('#sid').value?'on':''}" onclick="pick('${x}')">${esc(x)} · ${esc(String($('#sid').value===x?turns.length:''))}</div>`).join('')||'<div class="dim">尚无会话</div>'}
function pick(x){$('#sid').value=x;$('#log').innerHTML='';turns=[];refreshSessions();api('/api/history?sid='+encodeURIComponent(x)).then(d=>{if(d.history)add('ai','[历史] '+d.history,'')})}
async function renderTabs(){const d=await api('/api/panels');const names=['轨迹','插件','系统提示词','模型','指标'].concat((d.panels||[]).map(p=>p.title));$('#tabs').innerHTML=names.map(n=>`<button class="${n===tab?'on':''}" onclick="switchTab('${n.replace(/'/g,'')}')">${esc(n)}</button>`).join('');window._panels=d.panels||[]}
function switchTab(n){tab=n;renderTabs();render()}
function render(){
  let h='';
  if(tab==='轨迹'){h='<h3>TOOL TRACE</h3>'+(trace.length?'<table><tr><th>#</th><th>Stage</th><th>Tool</th><th>Detail</th></tr>'+trace.map((t,i)=>`<tr><td>${i+1}</td><td class="tag">${esc(t.stage)}</td><td>${esc(t.tool)}</td><td class="dim">${esc(t.detail)}</td></tr>`).join('')+'</table>':'<pre>发一条消息后，这里会显示 FatFishHarness 的调用轨迹。</pre>')+`<pre>⏱ ${last?last.latency_ms:'-'} ms · 校验 ${last&&last.verified?'通过':'拒绝/认输'}</pre>`}
  else if(tab==='插件'){api('/api/plugins').then(d=>{const c=d.composition||{};$('#panel').innerHTML='<h3>组合树 COMPOSITION</h3><pre>'+esc(JSON.stringify(c,null,2))+'</pre>'})}
  else if(tab==='系统提示词'){api('/api/prompt').then(d=>{$('#panel').innerHTML='<h3>SYSTEM PROMPT</h3><pre>'+esc(d.render)+'</pre><p class="dim">硬约束不可被插件覆盖 · hash '+esc(d.summary.hash)+'</p>'})}
  else if(tab==='模型'){api('/api/model').then(d=>{$('#panel').innerHTML='<h3>MODEL PROVIDER</h3><pre>'+esc(JSON.stringify(d,null,2))+'</pre><p class="dim">神经网络在魔搭创空间；断网/熔断自动回落无权重路径</p>'})}
  else if(tab==='指标'){api('/api/stats').then(d=>{$('#panel').innerHTML='<h3>RUNTIME</h3><pre>'+esc(JSON.stringify(d,null,2))+'</pre>'})}
  else{const p=(window._panels||[]).find(x=>x.title===tab);h='<h3>'+esc(tab)+'</h3><pre>'+esc(p?p.description:'插件面板')+'</pre><p class="dim">该面板由插件清单贡献，不含可执行代码。</p>'}
  if(h)$('#panel').innerHTML=h;
}
$('#send').onclick=()=>send($('#q').value.trim());
$('#q').onkeydown=e=>{if(e.key==='Enter')send($('#q').value.trim())};
$('#new').onclick=()=>{$('#sid').value='s'+Math.random().toString(36).slice(2,7);$('#log').innerHTML='';turns=[];refreshSessions()};
refresh();
</script></body></html>"""


def make_handler(ai: "MoonShadowAI"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code: int = 200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return {}

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                data = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            q = parse_qs(u.query)
            sid = q.get("sid", ["web"])[0]
            if u.path == "/api/ask":
                return self._send({"error": "use POST"}, 405)
            if u.path == "/api/stats":
                return self._send(ai.stats())
            if u.path == "/api/tools":
                return self._send({"tools": ai.tools()})
            if u.path == "/api/plugins":
                return self._send({"composition": ai.plugins.composition()})
            if u.path == "/api/panels":
                return self._send({"panels": ai.plugins.panels()})
            if u.path == "/api/prompt":
                return self._send({"render": ai.system_prompt.render(),
                                   "summary": ai.system_prompt.summary()})
            if u.path == "/api/model":
                p = ai.model_provider
                return self._send({"provider": p.stats(),
                                   "health": p.health(force=q.get("force", ["0"])[0] == "1"),
                                   "studio": "ModelScope Studio · Qwen2.5-0.5B GGUF"})
            if u.path == "/api/history":
                return self._send({"sid": sid, "history": ai.history(sid)})
            if u.path == "/api/sessions":
                return self._send({"sessions": list(ai.dialog.sessions)})
            return self._send({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            b = self._body()
            if u.path == "/api/ask":
                q, sid = b.get("q", "").strip(), b.get("sid", "web")
                if not q:
                    return self._send({"error": "empty question"}, 400)
                return self._send(ai.converse(q, sid))
            if u.path == "/api/plugin":
                ok, why = ai.plugins.set_enabled(b.get("name", ""), bool(b.get("enabled")))
                if ok:
                    ai.reload_plugins()
                return self._send({"ok": ok, "error": why,
                                   "composition": ai.plugins.composition()})
            if u.path == "/api/reload":
                n = ai.reload_plugins()
                return self._send({"ok": True, "plugins": n})
            return self._send({"error": "not found"}, 404)
    return Handler


def serve(ai: "MoonShadowAI", host: str = "127.0.0.1", port: int = 3080,
          open_browser: bool = True):
    srv = ThreadingHTTPServer((host, port), make_handler(ai))
    url = f"http://{host}:{port}"
    print(f"[web] MoonShadowAI V3 Tiya Web UI -> {url}")
    print(f"[web] 插件 {len(ai.plugins.active())} 个 · 系统提示词 {ai.system_prompt.summary()['hash']}")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] 已停止")
    finally:
        srv.server_close()

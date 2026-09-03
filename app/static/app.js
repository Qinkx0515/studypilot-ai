const state = { knowledgeBases: [], activeKb: null, mounted: new Set(), mode: "qa", sessionId: null, graph: { nodes: [], edges: [], scale: 1, x: 0, y: 0 } };
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `请求失败 (${response.status})`;
    try { detail = (await response.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  return response.json();
}
function toast(message) { const el = $("#toast"); el.textContent = message; el.classList.add("show"); setTimeout(() => el.classList.remove("show"), 2600); }
function escapeHtml(value = "") { return value.replace(/[&<>'"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[c])); }
function formatNumber(value) { return new Intl.NumberFormat("zh-CN").format(value || 0); }

const titles = {
  library: ["KNOWLEDGE BASES", "把资料变成可对话的学习系统"],
  chat: ["LEARNING COACH", "答案有依据，学习有反馈"],
  graph: ["KNOWLEDGE GRAPH", "看见概念之间的连接"],
  evaluation: ["EVALUATION", "持续测量检索与回答质量"],
};
function showView(view) {
  $$(".nav-item").forEach(item => item.classList.toggle("active", item.dataset.view === view));
  $$(".view").forEach(item => item.classList.toggle("active", item.id === `view-${view}`));
  [$("#viewEyebrow").textContent, $("#viewTitle").textContent] = titles[view];
  $("#newKbButton").style.display = view === "library" ? "block" : "none";
  if (view === "graph") loadGraph();
}

async function loadHealth() {
  try {
    const data = await api("/api/health");
    $("#healthDot").classList.add("online"); $("#healthText").textContent = "服务正常";
    $("#modelText").textContent = `${data.config.chat_model} · ${data.config.index_backend}`;
    $("#metricKb").textContent = formatNumber(data.stats.knowledge_bases);
    $("#metricDocs").textContent = formatNumber(data.stats.documents);
    $("#metricChunks").textContent = formatNumber(data.stats.chunks);
    $("#metricEdges").textContent = formatNumber(data.stats.graph_edges);
  } catch (error) { $("#healthText").textContent = "连接失败"; $("#modelText").textContent = error.message; }
}

async function loadKnowledgeBases() {
  state.knowledgeBases = await api("/api/knowledge-bases");
  $("#kbCount").textContent = `${state.knowledgeBases.length} 个`;
  const list = $("#kbList");
  if (!state.knowledgeBases.length) {
    list.className = "kb-list empty-state"; list.textContent = "还没有知识库，点击右上角开始创建。";
  } else {
    list.className = "kb-list";
    list.innerHTML = state.knowledgeBases.map(kb => `<button class="kb-card ${state.activeKb === kb.id ? "active" : ""}" data-kb="${kb.id}"><span class="kb-icon">${escapeHtml(kb.name.slice(0,1).toUpperCase())}</span><span><strong>${escapeHtml(kb.name)}</strong><small>${escapeHtml(kb.description || "独立知识空间")}</small></span><em>${kb.document_count} 文档</em></button>`).join("");
    $$(".kb-card").forEach(button => button.onclick = () => selectKnowledgeBase(button.dataset.kb));
  }
  renderMounts(); renderGraphOptions(); loadHealth();
}
async function selectKnowledgeBase(kbId) {
  state.activeKb = kbId;
  $$(".kb-card").forEach(item => item.classList.toggle("active", item.dataset.kb === kbId));
  const kb = state.knowledgeBases.find(item => item.id === kbId);
  $("#documentsTitle").textContent = kb?.name || "知识库文档";
  $("#fileInput").disabled = false; $("#uploadLabel").classList.remove("disabled");
  $("#webImportButton").disabled = false; $("#webImportButton").classList.remove("disabled");
  await loadDocuments();
}
async function loadDocuments() {
  if (!state.activeKb) return;
  const docs = await api(`/api/knowledge-bases/${state.activeKb}/documents`);
  const list = $("#documentList");
  if (!docs.length) { list.className = "document-list empty-state"; list.textContent = "暂无内容。上传 PDF、Markdown、TXT、HTML，或直接导入网站。"; return; }
  list.className = "document-list";
  list.innerHTML = docs.map(doc => `<article class="document-row"><span class="file-type">${doc.source_uri ? "WEB" : escapeHtml(doc.filename.split(".").pop().toUpperCase())}</span><span><strong>${escapeHtml(doc.filename)}</strong><small>${doc.source_uri ? escapeHtml(doc.source_uri) + " · " : ""}${formatNumber(doc.child_count)} 子块 · ${formatNumber(doc.char_count)} 字符 ${doc.error ? "· " + escapeHtml(doc.error) : ""}</small></span><span class="status ${doc.status}">${escapeHtml(doc.status)}</span></article>`).join("");
  if (docs.some(doc => !["ready", "failed"].includes(doc.status))) setTimeout(loadDocuments, 1300);
}
function renderMounts() {
  const el = $("#mountList");
  if (!state.knowledgeBases.length) { el.className = "mount-list empty-state"; el.textContent = "请先创建知识库。"; return; }
  el.className = "mount-list";
  el.innerHTML = state.knowledgeBases.map(kb => `<label class="mount-item"><input type="checkbox" value="${kb.id}" ${state.mounted.has(kb.id) ? "checked" : ""}><span>${escapeHtml(kb.name)} <small>(${kb.document_count})</small></span></label>`).join("");
  $$("#mountList input").forEach(input => input.onchange = () => input.checked ? state.mounted.add(input.value) : state.mounted.delete(input.value));
}
function renderGraphOptions() {
  const select = $("#graphKbSelect"), current = select.value;
  select.innerHTML = '<option value="">选择知识库</option>' + state.knowledgeBases.map(kb => `<option value="${kb.id}">${escapeHtml(kb.name)}</option>`).join("");
  if (state.knowledgeBases.some(kb => kb.id === current)) select.value = current;
}

function appendMessage(role, content, meta = "") {
  $(".welcome-message")?.remove();
  const element = document.createElement("div"); element.className = `message ${role}`;
  element.innerHTML = `${escapeHtml(content)}${meta ? `<span class="meta">${escapeHtml(meta)}</span>` : ""}`;
  $("#messageList").append(element); $("#messageList").scrollTop = $("#messageList").scrollHeight;
  return element;
}
function addTrace(event) {
  if (["started", "completed"].includes(event.event)) return;
  if ($("#traceList .muted")) $("#traceList").innerHTML = "";
  const item = document.createElement("li"); item.innerHTML = `<strong>${escapeHtml(event.label || event.event)}</strong><br><span>${escapeHtml(event.detail || "")}</span>`;
  $("#traceList").append(item);
  if (event.confidence != null) $("#confidenceBadge").textContent = `${Math.round(event.confidence * 100)}%`;
}
function renderCitations(citations) {
  if (!citations?.length) return;
  const wrap = document.createElement("div"); wrap.className = "citation-list";
  wrap.innerHTML = citations.map((item, index) => `<button class="citation" title="${escapeHtml(item.quote)}"><strong>[${index+1}]</strong>${escapeHtml(item.source_label || item.filename)}</button>`).join("");
  $("#messageList").append(wrap);
}
async function streamChat(payload) {
  const response = await fetch("/api/chat/stream", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload) });
  if (!response.ok) throw new Error((await response.json()).detail || "对话失败");
  const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = "";
  while (true) {
    const {value, done} = await reader.read(); if (done) break; buffer += decoder.decode(value, {stream:true});
    const parts = buffer.split("\n\n"); buffer = parts.pop();
    for (const part of parts) {
      const dataLine = part.split("\n").find(line => line.startsWith("data: ")); if (!dataLine) continue;
      const event = JSON.parse(dataLine.slice(6));
      if (event.event === "started") state.sessionId = event.session_id;
      else if (event.event === "completed") { appendMessage("assistant", event.answer, `置信度 ${Math.round((event.confidence || 0)*100)}%${event.refused ? " · 已拒答" : ""}`); renderCitations(event.citations); }
      else addTrace(event);
    }
  }
}

async function loadGraph() {
  const kbId = $("#graphKbSelect").value || state.activeKb || [...state.mounted][0];
  if (!kbId) return;
  $("#graphKbSelect").value = kbId;
  const data = await api(`/api/graph?knowledge_base_ids=${encodeURIComponent(kbId)}&limit=700`);
  state.graph.nodes = data.nodes; state.graph.edges = data.edges; layoutGraph(); drawGraph();
}
function layoutGraph() {
  const nodes = state.graph.nodes, width = $("#graphStage").clientWidth, height = $("#graphStage").clientHeight;
  const radius = Math.min(width, height) * .34;
  nodes.forEach((node, index) => { const angle = index / Math.max(1,nodes.length) * Math.PI * 2; node.x = width/2 + Math.cos(angle)*radius*(.55+Math.random()*.45); node.y = height/2 + Math.sin(angle)*radius*(.55+Math.random()*.45); });
  const lookup = Object.fromEntries(nodes.map(node => [node.id,node]));
  for (let step=0; step<80; step++) {
    for (const edge of state.graph.edges) { const a=lookup[edge.source_node_id], b=lookup[edge.target_node_id]; if(!a||!b) continue; const dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||1,force=(d-120)*.018; a.x+=dx/d*force;a.y+=dy/d*force;b.x-=dx/d*force;b.y-=dy/d*force; }
    for (let i=0;i<nodes.length;i++) for(let j=i+1;j<nodes.length;j++){ const a=nodes[i],b=nodes[j],dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||1;if(d<85){const f=(85-d)*.025;a.x-=dx/d*f;a.y-=dy/d*f;b.x+=dx/d*f;b.y+=dy/d*f;} }
  }
}
function drawGraph() {
  const svg=$("#graphSvg"), nodes=state.graph.nodes, edges=state.graph.edges, lookup=Object.fromEntries(nodes.map(node=>[node.id,node]));
  $("#graphEmpty").style.display = nodes.length ? "none" : "grid";
  const lines=edges.map(edge=>{const a=lookup[edge.source_node_id],b=lookup[edge.target_node_id];if(!a||!b)return "";return `<g><line class="graph-link" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/><text class="graph-edge-label" x="${(a.x+b.x)/2}" y="${(a.y+b.y)/2}">${escapeHtml(edge.relation)}</text></g>`}).join("");
  const points=nodes.map(node=>`<g class="graph-node" data-node="${node.id}" transform="translate(${node.x},${node.y})"><circle class="node-${escapeHtml(node.node_type)}" r="${10+Math.min(7,node.source_count||1)}"></circle><text x="15" y="4">${escapeHtml(node.label.slice(0,20))}</text></g>`).join("");
  svg.innerHTML=`<g id="graphViewport" transform="translate(${state.graph.x},${state.graph.y}) scale(${state.graph.scale})">${lines}${points}</g>`;
  $$(".graph-node").forEach(el=>el.addEventListener("click",()=>inspectNode(el.dataset.node)));
}
function inspectNode(id) { const node=state.graph.nodes.find(item=>item.id===id), edges=state.graph.edges.filter(e=>e.source_node_id===id||e.target_node_id===id); if(!node)return; const panel=$("#nodeInspector");panel.classList.remove("hidden");panel.innerHTML=`<button aria-label="关闭">×</button><p class="eyebrow">${escapeHtml(node.node_type.toUpperCase())}</p><h3>${escapeHtml(node.label)}</h3><p>${escapeHtml(node.description||"该节点由知识库文档自动抽取。")}</p><p><strong>${edges.length}</strong> 条关系 · <strong>${node.source_count}</strong> 个来源</p>${edges.slice(0,6).map(e=>`<p>→ ${escapeHtml(e.relation)} · ${escapeHtml(e.filename)}</p>`).join("")}`;panel.querySelector("button").onclick=()=>panel.classList.add("hidden"); }

$$('[data-view]').forEach(button => button.onclick = () => showView(button.dataset.view));
$("#newKbButton").onclick = () => $("#kbDialog").showModal(); $("#closeKbDialog").onclick = () => $("#kbDialog").close();
$("#webImportButton").onclick = () => { if (state.activeKb) $("#websiteDialog").showModal(); }; $("#closeWebsiteDialog").onclick = () => $("#websiteDialog").close();
$("#kbForm").onsubmit = async event => { event.preventDefault(); const data=Object.fromEntries(new FormData(event.target)); try { const kb=await api("/api/knowledge-bases",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)}); $("#kbDialog").close();event.target.reset();await loadKnowledgeBases();await selectKnowledgeBase(kb.id);toast("知识库已创建"); } catch(error){toast(error.message);} };
$("#fileInput").onchange = async event => { const file=event.target.files[0]; if(!file||!state.activeKb)return; const form=new FormData();form.append("file",file); try{await api(`/api/knowledge-bases/${state.activeKb}/documents`,{method:"POST",body:form});toast("文件已进入处理队列");await loadDocuments();}catch(error){toast(error.message);}event.target.value=""; };
$("#websiteForm").onsubmit = async event => { event.preventDefault(); if(!state.activeKb)return; const url=new FormData(event.target).get("url"); try{await api(`/api/knowledge-bases/${state.activeKb}/websites`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({url})});$("#websiteDialog").close();event.target.reset();toast("网站已抓取并进入处理队列");await loadDocuments();}catch(error){toast(error.message);} };
$$('[data-mode]').forEach(button => button.onclick = () => { state.mode=button.dataset.mode;$$('[data-mode]').forEach(item=>item.classList.toggle("active",item===button)); });
$("#chatForm").onsubmit = async event => { event.preventDefault(); const input=$("#queryInput"), query=input.value.trim();if(!query)return;if(!state.mounted.size){toast("请先挂载至少一个知识库");return;}appendMessage("user",query);input.value="";$("#traceList").innerHTML='<li class="muted">正在启动工作流…</li>';$("#confidenceBadge").textContent="—";try{await streamChat({query,session_id:state.sessionId,knowledge_base_ids:[...state.mounted],mode:state.mode});}catch(error){appendMessage("assistant",`请求失败：${error.message}`);} };
$("#graphKbSelect").onchange=loadGraph; $("#fitGraphButton").onclick=()=>{state.graph.scale=1;state.graph.x=0;state.graph.y=0;drawGraph();};
$("#graphSearch").oninput=event=>{const term=event.target.value.trim().toLowerCase();$$('.graph-node').forEach(el=>{const node=state.graph.nodes.find(n=>n.id===el.dataset.node);el.classList.toggle("highlight",!!term&&node.label.toLowerCase().includes(term));});};
$("#graphSvg").addEventListener("wheel",event=>{event.preventDefault();state.graph.scale=Math.max(.35,Math.min(2.6,state.graph.scale*(event.deltaY>0?.9:1.1)));drawGraph();},{passive:false});
let drag=null;$("#graphSvg").addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,ox:state.graph.x,oy:state.graph.y};e.currentTarget.setPointerCapture(e.pointerId);});$("#graphSvg").addEventListener("pointermove",e=>{if(!drag)return;state.graph.x=drag.ox+e.clientX-drag.x;state.graph.y=drag.oy+e.clientY-drag.y;drawGraph();});$("#graphSvg").addEventListener("pointerup",()=>drag=null);
$("#runEvalButton").onclick=async()=>{try{$("#evalLog").textContent="正在运行评测…";const result=await api("/api/evaluations/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({dataset_path:"evals/golden_cases.json",k:5})});$("#recallScore").textContent=(result.recall_at_k*100).toFixed(1)+"%";$("#mrrScore").textContent=result.mrr.toFixed(3);$("#evalLog").textContent=JSON.stringify(result,null,2);}catch(error){$("#evalLog").textContent=error.message;}};

Promise.all([loadHealth(), loadKnowledgeBases()]).catch(error => toast(error.message));

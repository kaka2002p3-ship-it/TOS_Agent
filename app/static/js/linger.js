/* Linger v3.2 Panels (Approvals, Wiki & Behavioral Rules, Team Plan, Tabular Data Ops & App Bootstrap) */
async function renderApprovalsPanelModal() {
  const res = await fetch("/api/v1/approvals/pending", { headers: apiHeaders() });
  if (res.status === 401) {
    openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
    return;
  }
  const data = res.ok ? await res.json() : { tickets: [] };
  const tickets = Array.isArray(data.tickets) ? data.tickets : [];
  const rows = tickets.length
    ? tickets.map((t) => {
      const safeId = escapeHtml(t.ticket_id);
      const diffHtml = t.diff_preview
        ? `<pre class="mt-2 max-h-40 overflow-auto rounded-lg bg-[#0f1013] p-2 font-mono text-[11px] text-slate-300">${escapeHtml(t.diff_preview)}</pre>`
        : "";
      return `
          <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3 space-y-2">
            <div class="flex items-start justify-between gap-2">
              <div>
                <div class="font-mono text-amber-300 font-medium">${safeId} • ${escapeHtml(t.action_type)}</div>
                <div class="text-slate-200 mt-0.5">${escapeHtml(t.summary)}</div>
                ${t.target_path ? `<div class="text-[11px] text-slate-400">File: <code>${escapeHtml(t.target_path)}</code></div>` : ""}
              </div>
              <div class="flex items-center gap-1.5 shrink-0">
                <button type="button" onclick="resolveApprovalTicket('${safeId}', true)" class="rounded-full bg-emerald-600/85 hover:bg-emerald-500 px-3 py-1 text-[11px] font-medium text-white transition">Duyệt</button>
                <button type="button" onclick="resolveApprovalTicket('${safeId}', false)" class="rounded-full bg-rose-600/80 hover:bg-rose-500 px-3 py-1 text-[11px] font-medium text-white transition">Từ chối</button>
              </div>
            </div>
            ${diffHtml}
          </div>`;
    }).join("")
    : `<p class="text-xs text-slate-400">Không có yêu cầu phê duyệt nào đang chờ.</p>`;
  openPanelModal(`Hàng đợi Phê duyệt (${tickets.length})`, `<div class="space-y-2.5 text-xs">${rows}</div>`);
}

window.resolveApprovalTicket = async function (ticketId, approve) {
  await fetch(`/api/v1/approvals/${encodeURIComponent(ticketId)}/resolve`, {
    method: "POST",
    headers: apiHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ approve: Boolean(approve), reviewer_note: approve ? "Approved via Web UI" : "Rejected via Web UI" }),
  });
  await renderApprovalsPanelModal();
};

async function renderWikiRulesPanelModal() {
  const [wikiRes, rulesRes] = await Promise.all([
    fetch("/api/v1/memory/wiki?limit=15", { headers: apiHeaders() }),
    fetch("/api/v1/memory/rules", { headers: apiHeaders() }),
  ]);
  if (wikiRes.status === 401 || rulesRes.status === 401) {
    openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
    return;
  }
  const wikiData = wikiRes.ok ? await wikiRes.json() : { pages: [] };
  const rulesData = rulesRes.ok ? await rulesRes.json() : { rules: [] };
  const pages = Array.isArray(wikiData.pages) ? wikiData.pages : [];
  const rules = Array.isArray(rulesData.rules) ? rulesData.rules : [];

  const rulesHtml = rules.length
    ? rules.map((r) => `
        <div class="rounded-lg border border-white/[0.06] bg-[#0f1013] p-2">
          <div class="flex items-center justify-between gap-2 text-[11px]">
            <span class="font-mono text-cyan-300">${escapeHtml(r.rule_key)}</span>
            <span class="text-slate-400">${escapeHtml(r.source_type)} • ${Number(r.confidence || 0).toFixed(2)}</span>
          </div>
          <div class="text-slate-200 mt-1">${escapeHtml(r.rule_text)}</div>
        </div>`).join("")
    : `<p class="text-slate-400">Chưa có luật hành vi nào.</p>`;

  const wikiHtml = pages.length
    ? pages.map((p) => `
        <div class="rounded-lg border border-white/[0.06] bg-white/[0.03] p-2.5">
          <div class="flex items-center justify-between gap-2">
            <span class="font-medium text-white">${escapeHtml(p.title)}</span>
            <span class="font-mono text-[10px] text-indigo-300">[[${escapeHtml(p.slug)}]]</span>
          </div>
          <div class="text-[11px] text-slate-300 mt-1 whitespace-pre-wrap">${escapeHtml(String(p.content_md || "").slice(0, 260))}</div>
        </div>`).join("")
    : `<p class="text-slate-400">Chưa có trang Wiki nào. Hãy chạy Linger Sleep để tổng hợp.</p>`;

  openPanelModal(
    `Wiki (${pages.length}) & Luật hành vi (${rules.length})`,
    `<div class="space-y-4 text-xs">
       <form onsubmit="submitDirectRule(event)" class="flex gap-2">
         <input id="directRuleKey" type="text" required placeholder="Mã luật (vd: concise)" class="w-32 rounded-xl border border-white/[0.1] bg-[#0f1013] px-2.5 py-1.5 text-xs text-white" />
         <input id="directRuleText" type="text" required placeholder="Chỉ thị hành vi (vd: Luôn trả lời ngắn gọn)" class="flex-1 rounded-xl border border-white/[0.1] bg-[#0f1013] px-2.5 py-1.5 text-xs text-white" />
         <button type="submit" class="rounded-xl bg-cyan-600 hover:bg-cyan-500 px-3 py-1.5 text-xs font-medium text-white">Thêm luật</button>
       </form>
       <div class="rounded-xl border border-white/[0.08] bg-[#0f1013] p-2.5 flex flex-wrap items-center gap-2">
         <input id="reactTopicInput" type="text" value="schedule" placeholder="Chủ đề (vd: schedule)" class="w-36 rounded-lg border border-white/[0.1] bg-white/[0.04] px-2 py-1 text-[11px] text-white" />
         <button type="button" onclick="sendReactionSignal('accepted')" class="rounded-full bg-emerald-600/80 hover:bg-emerald-500 px-2.5 py-1 text-[11px] text-white">Thích (Accepted)</button>
         <button type="button" onclick="sendReactionSignal('expedited')" class="rounded-full bg-amber-600/80 hover:bg-amber-500 px-2.5 py-1 text-[11px] text-white">Ưu tiên sớm</button>
         <button type="button" onclick="sendReactionSignal('rejected')" class="rounded-full bg-rose-600/80 hover:bg-rose-500 px-2.5 py-1 text-[11px] text-white">Không làm phiền</button>
       </div>
       <div>
         <div class="text-[11px] font-medium text-slate-400 mb-1.5">Luật hành vi đang áp dụng (Dreaming)</div>
         <div class="space-y-1.5">${rulesHtml}</div>
       </div>
       <div>
         <div class="text-[11px] font-medium text-slate-400 mb-1.5">Trang Wiki cục bộ (FTS5)</div>
         <div class="space-y-1.5">${wikiHtml}</div>
       </div>
     </div>`
  );
}

window.submitDirectRule = async function (ev) {
  ev.preventDefault();
  const k = document.getElementById("directRuleKey")?.value?.trim();
  const t = document.getElementById("directRuleText")?.value?.trim();
  if (!k || !t) return;
  await fetch("/api/v1/memory/rules/direct", {
    method: "POST",
    headers: apiHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ rule_key: k, rule_text: t }),
  });
  await renderWikiRulesPanelModal();
};

window.sendReactionSignal = async function (reaction, topicOverride = null, summaryOverride = null, refreshModal = true) {
  const topic = String(topicOverride || document.getElementById("reactTopicInput")?.value?.trim() || "general");
  const summary = String(summaryOverride || `Phản hồi từ Web UI (${reaction})`);
  const res = await fetch("/api/v1/interactions/react", {
    method: "POST",
    headers: apiHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      event_type: "ui_feedback",
      topic_key: topic,
      summary,
      user_reaction: reaction,
    }),
  });
  if (refreshModal && panelDialog.open) {
    await renderWikiRulesPanelModal();
  }
  return res.ok;
};

let teamRefreshTimers = [];

function clearTeamRefreshTimers() {
  for (const tid of teamRefreshTimers) {
    clearTimeout(tid);
  }
  teamRefreshTimers = [];
}

async function renderTeamPlanPanelModal() {
  clearTeamRefreshTimers();
  const res = await fetch("/api/v1/team", { headers: apiHeaders() });
  if (res.status === 401) {
    openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
    return;
  }
  const data = res.ok ? await res.json() : { plan: { tasks: [] } };
  const plan = data.plan || { tasks: [] };
  const tasks = Array.isArray(plan.tasks) ? plan.tasks : [];
  const taskRows = tasks.length
    ? tasks.map((t) => {
      const hasDetail = Boolean(t.result_detail_md);
      const safeSlug = t.report_slug ? escapeHtml(t.report_slug) : "";
      const slugBtn = safeSlug
        ? `<button type="button" onclick="openWikiReportModal('${safeSlug}')" class="rounded-full bg-indigo-500/20 hover:bg-indigo-500/35 border border-indigo-400/30 px-2.5 py-0.5 text-[10px] font-medium text-indigo-200 transition">Mở trang Wiki</button>`
        : "";
      const detailBlock = hasDetail
        ? `<details class="mt-2 rounded-lg border border-white/[0.08] bg-[#0f1013] overflow-hidden">
             <summary class="cursor-pointer select-none px-2.5 py-1.5 text-[11px] font-medium text-sky-300 hover:text-sky-200 transition">Xem báo cáo chi tiết</summary>
             <div class="px-3 pb-3 pt-2 border-t border-white/[0.06] text-[12px] text-slate-200">${formatReplyHtml(t.result_detail_md)}</div>
           </details>`
        : "";
      return `
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-2.5">
          <div class="flex items-center justify-between gap-2">
            <span class="font-mono text-violet-300">${escapeHtml(t.task_id)} • [${escapeHtml(t.role)}]</span>
            <div class="flex items-center gap-1.5">
              ${slugBtn}
              <span class="rounded-full bg-white/[0.08] px-2 py-0.5 text-[10px] text-slate-200">${escapeHtml(t.status)}</span>
            </div>
          </div>
          <div class="text-white mt-1">${escapeHtml(t.title)}</div>
          ${t.result_summary ? `<div class="text-[11px] text-emerald-300 mt-1">${escapeHtml(t.result_summary)}</div>` : ""}
          ${detailBlock}
        </div>`;
    }).join("")
    : `<p class="text-slate-400">Chưa có task nào trong workspace/team.md.</p>`;

  openPanelModal(
    "Kế hoạch Team (workspace/team.md)",
    `<div class="space-y-3 text-xs">
       <div class="rounded-xl border border-white/[0.08] bg-[#0f1013] p-3 flex items-start justify-between gap-2">
         <div class="min-w-0">
           <div class="text-slate-400">Mục tiêu hiện tại:</div>
           <div class="text-slate-100 font-medium mt-0.5">${escapeHtml(plan.goal || "")}</div>
         </div>
         <button type="button" onclick="refreshTeamPlanPanel()" class="shrink-0 rounded-full bg-white/[0.07] hover:bg-white/[0.14] px-2.5 py-1 text-[11px] text-slate-200 transition" title="Làm mới trạng thái">↻ Làm mới</button>
       </div>
       <form onsubmit="submitDelegateGoal(event)" class="flex gap-2">
         <input id="teamGoalInput" type="text" required placeholder="Giao mục tiêu mới cho TeamOrchestrator..." class="flex-1 rounded-xl border border-white/[0.1] bg-[#0f1013] px-3 py-1.5 text-xs text-white" />
         <button type="submit" class="rounded-xl bg-violet-600 hover:bg-violet-500 px-3 py-1.5 text-xs font-medium text-white">Giao việc</button>
       </form>
       <div class="space-y-1.5">${taskRows}</div>
     </div>`
  );
}

window.refreshTeamPlanPanel = renderTeamPlanPanelModal;

window.openWikiReportModal = async function (slug) {
  if (!slug) return;
  const res = await fetch(`/api/v1/memory/wiki/${encodeURIComponent(slug)}`, { headers: apiHeaders() });
  if (!res.ok) {
    openPanelModal("Không tìm thấy trang Wiki", `<p class="text-xs text-rose-300">Không thể tải trang <code>${escapeHtml(slug)}</code> (HTTP ${res.status}).</p>`);
    return;
  }
  const data = await res.json();
  const page = data.page || {};
  openPanelModal(
    page.title || `Wiki: ${slug}`,
    `<div class="space-y-3 text-xs">
       <div class="flex items-center justify-between gap-2 pb-2 border-b border-white/[0.08]">
         <span class="font-mono text-[11px] text-indigo-300">[[${escapeHtml(page.slug || slug)}]] • ${escapeHtml(page.category || "wiki")}</span>
         <button type="button" onclick="refreshTeamPlanPanel()" class="rounded-full bg-white/[0.07] hover:bg-white/[0.14] px-2.5 py-1 text-[11px] text-slate-200 transition">← Kế hoạch Team</button>
       </div>
       <div class="text-sm text-slate-100">${formatReplyHtml(page.content_md || "")}</div>
     </div>`
  );
};

window.submitDelegateGoal = async function (ev) {
  ev.preventDefault();
  const g = document.getElementById("teamGoalInput")?.value?.trim();
  if (!g) return;
  await fetch("/api/v1/tasks/delegate", {
    method: "POST",
    headers: apiHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ goal: g, execute_background: true }),
  });
  await renderTeamPlanPanelModal();
  for (const delayMs of [900, 2200]) {
    teamRefreshTimers.push(
      setTimeout(() => {
        if (panelDialog.open && document.getElementById("teamGoalInput")) {
          renderTeamPlanPanelModal();
        }
      }, delayMs)
    );
  }
};

const openApprovalsPanelBtn = document.getElementById("openApprovalsPanelBtn");
if (openApprovalsPanelBtn) openApprovalsPanelBtn.addEventListener("click", renderApprovalsPanelModal);
const openWikiRulesPanelBtn = document.getElementById("openWikiRulesPanelBtn");
if (openWikiRulesPanelBtn) openWikiRulesPanelBtn.addEventListener("click", renderWikiRulesPanelModal);
const openTeamPlanPanelBtn = document.getElementById("openTeamPlanPanelBtn");
if (openTeamPlanPanelBtn) openTeamPlanPanelBtn.addEventListener("click", renderTeamPlanPanelModal);
const openDataOpsPanelBtn = document.getElementById("openDataOpsPanelBtn");
if (openDataOpsPanelBtn) openDataOpsPanelBtn.addEventListener("click", renderDataOpsPanelModal);

async function renderDataOpsPanelModal() {
  const res = await fetch("/api/v1/data/files", { headers: apiHeaders() });
  if (res.status === 401) {
    openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
    return;
  }
  const data = res.ok ? await res.json() : { files: [] };
  const files = Array.isArray(data.files) ? data.files : [];
  const uploadBar = `
    <div class="flex items-center justify-between gap-2 pb-2 border-b border-white/[0.08]">
      <span class="text-xs text-slate-400">Hỗ trợ CSV, XLSX, JSON (100% offline)</span>
      <label class="cursor-pointer rounded-full bg-teal-600/85 hover:bg-teal-500 px-3 py-1 text-xs font-medium text-white transition">
        + Tải dữ liệu bảng
        <input id="tabularUploadInput" type="file" accept=".csv,.xlsx,.json" class="hidden" onchange="handleTabularUpload(this)" />
      </label>
    </div>
    <div id="tabularUploadStatus" class="hidden text-xs text-teal-300">Đang tải lên...</div>`;
  const rows = files.length
    ? files.map((f) => {
      const safeName = escapeHtml(f.file_name);
      const jsName = JSON.stringify(f.file_name || "").replace(/"/g, "&quot;");
      const sizeKb = (Number(f.size_bytes || 0) / 1024).toFixed(1);
      return `
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3 flex items-center justify-between gap-3">
          <div class="min-w-0">
            <div class="font-medium text-white truncate">${safeName}</div>
            <div class="text-[11px] text-slate-400">${escapeHtml(f.extension)} • ${sizeKb} KB</div>
          </div>
          <button type="button" onclick="runTabularAnalysis(${jsName})" class="shrink-0 rounded-full bg-teal-500/20 hover:bg-teal-500/35 border border-teal-400/30 px-3 py-1 text-xs font-medium text-teal-200 transition">Phân tích ngay</button>
        </div>`;
    }).join("")
    : `<p class="text-slate-400">Chưa có tệp bảng nào trong <code>data/uploads/</code>.</p>`;
  openPanelModal(`Dữ liệu Bảng Cục bộ (${files.length})`, `<div class="space-y-2.5 text-xs">${uploadBar}${rows}<div id="dataAnalysisPreview" class="hidden rounded-xl border border-teal-400/25 bg-[#0f1013] p-3 text-[11px] font-mono text-teal-200 whitespace-pre-wrap"></div></div>`);
}

window.handleTabularUpload = async function (input) {
  const file = input && input.files && input.files[0];
  if (!file) return;
  const stEl = document.getElementById("tabularUploadStatus");
  if (stEl) {
    stEl.classList.remove("hidden");
    stEl.textContent = `Đang tải "${file.name}"...`;
  }
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/v1/data/upload", {
      method: "POST",
      headers: apiHeaders(),
      body: fd,
    });
    if (res.ok) {
      await renderDataOpsPanelModal();
    } else if (stEl) {
      const err = await res.json().catch(() => ({}));
      stEl.className = "text-xs text-rose-300";
      stEl.textContent = err.detail || `Tải lên thất bại (HTTP ${res.status})`;
    }
  } catch (e) {
    if (stEl) {
      stEl.className = "text-xs text-rose-300";
      stEl.textContent = `Lỗi tải lên: ${e.message}`;
    }
  }
};

window.runTabularAnalysis = async function (fileName) {
  const preview = document.getElementById("dataAnalysisPreview");
  if (preview) {
    preview.classList.remove("hidden");
    preview.textContent = `Đang ủy thác DATA_ANALYST phân tích '${fileName}'...`;
  }
  const res = await fetch("/api/v1/tasks/delegate", {
    method: "POST",
    headers: apiHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      goal: `Phân tích file dữ liệu ${fileName}`,
      tasks: [
        {
          task_id: "task-data-ui",
          title: `Phân tích offline ${fileName}`,
          role: "DATA_ANALYST",
          objective: `Phân tích thống kê file ${fileName}`,
          priority: 1,
        },
      ],
      execute_background: true,
    }),
  });
  if (res.ok && preview) {
    preview.textContent = `Đã đưa tác vụ phân tích '${fileName}' vào hàng đợi nền DATA_ANALYST. Mở 'Kế hoạch Team' để xem kết quả chi tiết.`;
  } else if (preview) {
    preview.textContent = `Không thể tạo tác vụ phân tích (HTTP ${res.status}).`;
  }
};

/* Proactive SSE Toast Notifications + 1-Click Dreaming Reactions (F3) */
const shownToastEventIds = new Set();
let notificationAbortCtrl = null;

function renderProactiveToast(evt) {
  const container = document.getElementById("proactiveToastContainer");
  if (!container || !evt || !evt.message) return;
  const evtId = String(evt.event_id || `${evt.topic_key}:${evt.message}`);
  if (shownToastEventIds.has(evtId)) return;
  shownToastEventIds.add(evtId);

  const toast = document.createElement("div");
  toast.className = "pointer-events-auto toast-enter rounded-2xl border border-blue-400/30 bg-[#1a1c22]/95 backdrop-blur p-3.5 shadow-2xl shadow-black/70 text-xs space-y-2.5";
  const topic = String(evt.topic_key || "general");
  const message = String(evt.message || "");
  const safeTopic = escapeHtml(topic);
  const safeMsg = escapeHtml(message);

  toast.innerHTML = `
    <div class="flex items-start justify-between gap-2">
      <div>
        <div class="font-mono text-[10px] uppercase tracking-wider text-sky-300">Thông báo • ${safeTopic}</div>
        <div class="text-slate-100 mt-1 leading-relaxed">${safeMsg}</div>
      </div>
      <button type="button" data-toast-close class="text-slate-400 hover:text-white px-1" aria-label="Đóng thông báo">✕</button>
    </div>
    <div class="flex items-center gap-1.5 flex-wrap">
      <button type="button" data-toast-react="accepted" class="rounded-full bg-emerald-600/85 hover:bg-emerald-500 px-2.5 py-1 text-[11px] font-medium text-white transition">Hữu ích</button>
      <button type="button" data-toast-react="rejected" class="rounded-full bg-rose-600/80 hover:bg-rose-500 px-2.5 py-1 text-[11px] font-medium text-white transition">Bỏ qua</button>
      <button type="button" data-toast-react="expedited" class="rounded-full bg-amber-600/85 hover:bg-amber-500 px-2.5 py-1 text-[11px] font-medium text-white transition">Đẩy sớm</button>
    </div>`;

  const closeBtn = toast.querySelector("[data-toast-close]");
  if (closeBtn) closeBtn.addEventListener("click", () => toast.remove());
  toast.querySelectorAll("[data-toast-react]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const reaction = btn.getAttribute("data-toast-react");
      btn.disabled = true;
      await window.sendReactionSignal(reaction, topic, message, false);
      toast.remove();
    });
  });

  container.appendChild(toast);
  while (container.children.length > 4) {
    container.firstElementChild.remove();
  }
}

async function startNotificationStream() {
  if (!API_KEY) return;
  if (notificationAbortCtrl) {
    notificationAbortCtrl.abort();
  }
  notificationAbortCtrl = new AbortController();
  const { signal } = notificationAbortCtrl;

  try {
    const res = await fetch("/api/v1/notifications/stream", {
      headers: apiHeaders(),
      signal,
    });
    if (!res.ok || !res.body) return;
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        for (const ln of frame.split("\n")) {
          if (!ln.startsWith("data:")) continue;
          const payloadStr = ln.slice(5).trim();
          if (!payloadStr) continue;
          try {
            renderProactiveToast(JSON.parse(payloadStr));
          } catch (_) { }
        }
      }
    }
  } catch (err) {
    if (err && err.name === "AbortError") return;
  }
}

(async function bootstrapApp() {
  setLayoutMode(true);
  if (!API_KEY && !apiKeyPromptShown) {
    apiKeyPromptShown = true;
    openApiKeySettingsModal("Chưa có X-API-Key trên trình duyệt. Hãy nhập TOS_API_KEY trong file .env để sử dụng.");
    return;
  }
  const [items] = await Promise.all([loadConversationsList(), loadSidebarMetadata()]);
  const savedPref = localStorage.getItem(CONV_STORAGE_KEY);
  if (savedPref && savedPref !== "__new__" && items.some((c) => c.conversation_id === savedPref)) {
    await loadConversation(savedPref, false);
  }
  startNotificationStream();
})();

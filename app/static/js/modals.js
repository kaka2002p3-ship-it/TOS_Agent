/* Books Viewer, Memories, Briefing, Sleep Engine, Tools/Traces, ICS Import & Settings Modals */
async function openBookViewer(fileName, bookTitle, targetPage = 1) {
  if (!fileName) return;
  if (!API_KEY) {
    openApiKeySettingsModal("Vui lòng nhập X-API-Key trước khi mở tài liệu cục bộ.");
    return;
  }
  if (panelDialog.open) panelDialog.close();
  if (!desktopMedia.matches) closeDrawer();

  revokeViewerBlobUrl();
  const pageNum = Math.max(1, Number(targetPage) || 1);
  activeViewerBook = { fileName, title: bookTitle || fileName };
  bookViewerTitle.textContent = pageNum > 1 ? `${bookTitle || fileName} (Trang ${pageNum})` : (bookTitle || fileName);
  bookViewerNewTabLink.classList.add("hidden");
  bookViewerBody.innerHTML = `<div class="h-full flex items-center justify-center text-sm text-slate-400">Đang mở tài liệu...</div>`;
  bookViewerDialog.showModal();

  const ext = String(fileName).toLowerCase().split(".").pop();
  const fileEndpoint = `/api/v1/books/${encodeURIComponent(fileName)}/file`;

  if (ext === "pdf") {
    try {
      const res = await fetch(fileEndpoint, { headers: apiHeaders() });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        if (res.status === 401) {
          bookViewerDialog.close();
          openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
          return;
        }
        bookViewerBody.innerHTML = `<div class="p-6 text-sm text-rose-300">Không thể tải PDF: ${escapeHtml(err.detail || `HTTP ${res.status}`)}</div>`;
        return;
      }
      const rawBlob = await res.blob();
      const pdfBlob = rawBlob.type === "application/pdf" ? rawBlob : new Blob([rawBlob], { type: "application/pdf" });
      activeViewerBlobUrl = URL.createObjectURL(pdfBlob);
      const pdfUrl = `${activeViewerBlobUrl}#page=${pageNum}&view=FitH`;
      bookViewerNewTabLink.href = pdfUrl;
      bookViewerNewTabLink.removeAttribute("download");
      bookViewerNewTabLink.classList.remove("hidden");
      bookViewerBody.innerHTML = `<iframe src="${pdfUrl}" title="${escapeHtml(bookTitle || fileName)}" class="w-full h-full border-0 bg-[#1a1b1f]"></iframe>`;
    } catch (e) {
      bookViewerBody.innerHTML = `<div class="p-6 text-sm text-rose-300">Lỗi khi tải PDF: ${escapeHtml(e.message)}</div>`;
    }
    return;
  }

  if (ext === "txt" || ext === "md") {
    try {
      const res = await fetch(fileEndpoint, { headers: apiHeaders() });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        if (res.status === 401) {
          bookViewerDialog.close();
          openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
          return;
        }
        bookViewerBody.innerHTML = `<div class="p-6 text-sm text-rose-300">Không thể tải sách: ${escapeHtml(err.detail || `HTTP ${res.status}`)}</div>`;
        return;
      }
      const text = await res.text();
      bookViewerBody.innerHTML = `<pre class="chat-scroll h-full overflow-y-auto p-5 text-xs sm:text-sm font-mono text-slate-200 whitespace-pre-wrap leading-relaxed">${escapeHtml(text)}</pre>`;
    } catch (e) {
      bookViewerBody.innerHTML = `<div class="p-6 text-sm text-rose-300">Lỗi khi tải sách: ${escapeHtml(e.message)}</div>`;
    }
    return;
  }

  try {
    const res = await fetch(fileEndpoint, { headers: apiHeaders() });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      if (res.status === 401) {
        bookViewerDialog.close();
        openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
        return;
      }
      bookViewerBody.innerHTML = `<div class="p-6 text-sm text-rose-300">Không thể tải tệp: ${escapeHtml(err.detail || `HTTP ${res.status}`)}</div>`;
      return;
    }
    const blob = await res.blob();
    activeViewerBlobUrl = URL.createObjectURL(blob);
    bookViewerNewTabLink.href = activeViewerBlobUrl;
    bookViewerNewTabLink.setAttribute("download", fileName);
    bookViewerNewTabLink.classList.remove("hidden");
    bookViewerBody.innerHTML = `
      <div class="h-full flex flex-col items-center justify-center p-6 text-center space-y-4">
        <p class="text-sm text-slate-300">Định dạng <code>.${escapeHtml(ext)}</code> không hỗ trợ xem trực tiếp trong khung trình duyệt.</p>
        <a href="${activeViewerBlobUrl}" download="${escapeHtml(fileName)}" class="rounded-full bg-blue-600 hover:bg-blue-500 px-4 py-2 text-xs font-medium text-white transition">Tải về / Mở bằng ứng dụng ngoài</a>
      </div>`;
  } catch (e) {
    bookViewerBody.innerHTML = `<div class="p-6 text-sm text-rose-300">Lỗi khi tải tệp: ${escapeHtml(e.message)}</div>`;
  }
}
window.openBookViewer = openBookViewer;

window.openBookFromCitation = async function (btn) {
  const cit = btn.getAttribute("data-cit") || "";
  if (!cachedBooks.length) {
    await loadSidebarMetadata();
  }
  const bookHead = cit.split(" - ")[0].trim().toLowerCase();
  const pageMatch = cit.match(/Trang\s+(\d+)/i);
  const pageNum = pageMatch ? Number(pageMatch[1]) : 1;
  const foundBook =
    cachedBooks.find((b) => {
      const t = String(b.book_title || "").toLowerCase();
      const f = String(b.file_name || "").toLowerCase();
      return (t && (t.includes(bookHead) || bookHead.includes(t))) || (f && f.includes(bookHead));
    }) || cachedBooks[0];
  if (foundBook) {
    await openBookViewer(foundBook.file_name, foundBook.book_title || foundBook.file_name, pageNum);
  }
};

async function renderBooksPanelModal() {
  await loadSidebarMetadata();
  const uploadBar = `
    <div class="flex items-center justify-between gap-2 pb-2 border-b border-white/[0.08]">
      <span class="text-xs text-slate-400">Hỗ trợ PDF, DOCX, TXT, MD, EPUB</span>
      <label class="cursor-pointer rounded-full bg-indigo-600/85 hover:bg-indigo-500 px-3 py-1 text-xs font-medium text-white transition">
        + Tải sách mới
        <input id="bookUploadInput" type="file" accept=".pdf,.docx,.txt,.md,.epub" class="hidden" onchange="handleBookUpload(this)" />
      </label>
    </div>
    <div id="bookUploadStatus" class="hidden text-xs text-blue-300">Đang tải lên và lập chỉ mục...</div>`;
  const rows = cachedBooks.length
    ? cachedBooks.map((b) => {
      const safeFile = JSON.stringify(b.file_name || "").replace(/"/g, "&quot;");
      const safeTitle = JSON.stringify(b.book_title || b.file_name || "").replace(/"/g, "&quot;");
      return `
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div class="min-w-0">
            <div class="font-medium text-white truncate">${escapeHtml(b.book_title || b.file_name)}</div>
            <div class="text-xs text-slate-400 mt-0.5 break-all">${escapeHtml(b.file_name)} • ${b.total_sections || 0} trang/mục • ${b.total_chunks || 0} đoạn chỉ mục</div>
          </div>
          <div class="flex items-center gap-2 shrink-0">
            <button type="button" onclick="openBookViewer(${safeFile}, ${safeTitle})" class="rounded-full bg-emerald-500/20 hover:bg-emerald-500/35 border border-emerald-400/30 px-3 py-1 text-xs font-medium text-emerald-200 transition">Xem sách</button>
            <button type="button" onclick="askFromModal(${safeTitle})" class="rounded-full bg-blue-500/20 hover:bg-blue-500/35 px-3 py-1 text-xs font-medium text-blue-200 transition">Hỏi ngay</button>
          </div>
        </div>`;
    }).join("")
    : `<p class="text-slate-400">Chưa có tài liệu nào trong thư mục data/books/.</p>`;
  openPanelModal("Thư viện giáo trình cục bộ", uploadBar + rows);
}

window.handleBookUpload = async function (input) {
  const file = input && input.files && input.files[0];
  if (!file) return;
  const statusEl = document.getElementById("bookUploadStatus");
  if (statusEl) {
    statusEl.classList.remove("hidden");
    statusEl.textContent = `Đang tải "${file.name}" và lập chỉ mục...`;
  }
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/v1/books/upload", {
      method: "POST",
      headers: apiHeaders(),
      body: fd,
    });
    if (res.ok) {
      await renderBooksPanelModal();
    } else if (statusEl) {
      const err = await res.json().catch(() => ({}));
      statusEl.className = "text-xs text-rose-300";
      statusEl.textContent = err.detail || `Upload thất bại (HTTP ${res.status})`;
    }
  } catch (e) {
    if (statusEl) {
      statusEl.className = "text-xs text-rose-300";
      statusEl.textContent = `Lỗi tải lên: ${e.message}`;
    }
  }
};

document.getElementById("openBooksPanelBtn").addEventListener("click", renderBooksPanelModal);

window.askFromModal = function (title) {
  panelDialog.close();
  if (!desktopMedia.matches) closeDrawer();
  const q = String(title).toLowerCase().includes("hoc may")
    ? "chi tiết về chương 1 sách học máy"
    : `Tóm tắt toàn bộ quyển sách "${title}"`;
  sendQuery(q);
};

async function renderMemoriesPanelModal() {
  const res = await fetch("/api/v1/memory", { headers: apiHeaders() });
  const data = res.ok ? await res.json() : { long_term_memories: [] };
  const ltms = data.long_term_memories || [];
  const addForm = `
    <form onsubmit="addLongTermMemoryFromModal(event)" class="flex items-center gap-2 pb-2 border-b border-white/[0.08]">
      <label for="newLtmInput" class="sr-only">Thêm ghi nhớ mới</label>
      <input id="newLtmInput" type="text" required placeholder="VD: Thứ 6 kiểm tra giữa kỳ môn Học máy..." class="flex-1 rounded-xl border border-white/[0.1] bg-[#0f1013] px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-400/60" />
      <button type="submit" class="shrink-0 rounded-xl bg-blue-600 hover:bg-blue-500 px-3 py-1.5 text-xs font-medium text-white transition">Thêm</button>
    </form>`;
  const rows = ltms.length
    ? ltms.map((m) => `
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3 flex items-start justify-between gap-3">
          <div class="min-w-0">
            <div class="text-[11px] uppercase tracking-wider text-blue-300 mb-1">${escapeHtml(m.category || "note")}</div>
            <div class="text-slate-100 break-words">${escapeHtml(m.fact_text)}</div>
          </div>
          <button type="button" onclick="deleteLongTermMemoryItem(${Number(m.id)})" title="Xóa ghi nhớ này" class="shrink-0 rounded-lg border border-white/[0.08] hover:border-rose-500/60 hover:bg-rose-500/15 px-2 py-1 text-[11px] text-slate-400 hover:text-rose-300 transition">Xóa</button>
        </div>`).join("")
    : `<p class="text-slate-400">Chưa có ghi nhớ dài hạn nào.</p>`;
  openPanelModal("Bộ nhớ dài hạn (SQLite)", addForm + rows);
}

window.addLongTermMemoryFromModal = async function (ev) {
  ev.preventDefault();
  const inp = document.getElementById("newLtmInput");
  const val = inp ? inp.value.trim() : "";
  if (!val) return;
  const res = await fetch("/api/v1/memory/long-term", {
    method: "POST",
    headers: apiHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ fact_text: val, category: "note", device_name: DEVICE_NAME }),
  });
  if (res.ok) {
    await renderMemoriesPanelModal();
  }
};

window.deleteLongTermMemoryItem = async function (memId) {
  const res = await fetch(`/api/v1/memory/long-term/${Number(memId)}`, {
    method: "DELETE",
    headers: apiHeaders(),
  });
  if (res.ok) {
    await renderMemoriesPanelModal();
  }
};

document.getElementById("openMemoriesPanelBtn").addEventListener("click", renderMemoriesPanelModal);

async function renderBriefingPanelModal() {
  if (!desktopMedia.matches) closeDrawer();
  openPanelModal("Điểm tin học tập hôm nay", `<div class="text-xs text-slate-400">Đang tổng hợp lịch học & ghi nhớ...</div>`);
  try {
    const res = await fetch("/api/v1/briefing", { headers: apiHeaders() });
    if (!res.ok) {
      panelDialogBody.innerHTML = `<div class="text-xs text-rose-300">Không thể tải điểm tin (HTTP ${res.status}).</div>`;
      return;
    }
    const b = await res.json();
    panelDialogBody.innerHTML = `
      <div class="space-y-3 text-sm">
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3.5 text-slate-100">${formatReplyHtml(b.briefing_text || "")}</div>
        <div class="flex items-center justify-between gap-2">
          <span id="telegramPushStatus" class="text-xs text-slate-400"></span>
          <button type="button" id="pushTelegramBriefBtn" class="rounded-full bg-blue-600/85 hover:bg-blue-500 px-3.5 py-1.5 text-xs font-medium text-white transition">Đẩy qua Telegram</button>
        </div>
      </div>`;
    const pushBtn = document.getElementById("pushTelegramBriefBtn");
    if (pushBtn) {
      pushBtn.addEventListener("click", async () => {
        const stEl = document.getElementById("telegramPushStatus");
        if (stEl) stEl.textContent = "Đang gửi...";
        const pRes = await fetch("/api/v1/briefing/notify", { method: "POST", headers: apiHeaders() });
        const pData = pRes.ok ? await pRes.json() : {};
        const tg = pData.telegram || {};
        if (stEl) {
          stEl.className = tg.sent ? "text-xs text-emerald-300" : "text-xs text-amber-300";
          stEl.textContent = tg.sent
            ? "Đã gửi điểm tin qua Telegram!"
            : (tg.reason === "missing_telegram_config" ? "Chưa cấu hình TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID trong .env" : `Chưa gửi được: ${tg.reason || "error"}`);
        }
      });
    }
  } catch (e) {
    panelDialogBody.innerHTML = `<div class="text-xs text-rose-300">Lỗi tải điểm tin: ${escapeHtml(e.message)}</div>`;
  }
}
const openBriefingBtn = document.getElementById("openBriefingBtn");
if (openBriefingBtn) openBriefingBtn.addEventListener("click", renderBriefingPanelModal);

async function renderSleepPanelModal() {
  const res = await fetch("/api/v1/sleep/status", { headers: apiHeaders() });
  if (res.status === 401) {
    openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
    return;
  }
  if (!res.ok) {
    openPanelModal("Pha Ngủ (Sleep Engine)", `<div class="text-xs text-rose-300">Không thể tải trạng thái Sleep (HTTP ${res.status}).</div>`);
    return;
  }
  const s = await res.json();
  const pending = s.pending || {};
  const clusters = pending.clusters || {};
  const clusterRows = Object.keys(clusters).length
    ? Object.entries(clusters).map(([sig, cnt]) => {
      const isReady = cnt >= (pending.min_cluster_size || 3);
      return `<div class="flex items-center justify-between text-xs py-1 border-b border-white/[0.05]">
          <span class="font-mono text-slate-200 truncate">${escapeHtml(sig)}</span>
          <span class="rounded-full px-2 py-0.5 text-[11px] ${isReady ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-700/60 text-slate-300"}">${cnt} trace${isReady ? " (Sẵn sàng)" : ""}</span>
        </div>`;
    }).join("")
    : `<p class="text-xs text-slate-400">Chưa có wake trace nào đang chờ hợp nhất.</p>`;

  openPanelModal(
    "Quản trị Pha Ngủ (Sleep Consolidation)",
    `<div class="space-y-3 text-xs">
       <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3 space-y-1.5">
         <div>Tự động Sleep nền: <strong class="${s.auto_sleep_enabled ? "text-emerald-400" : "text-slate-300"}">${s.auto_sleep_enabled ? "Bật" : "Tắt"}</strong> (chu kỳ ${s.interval_seconds || 1800}s)</div>
         <div>Traces đang chờ: <strong class="text-white">${pending.total_pending_traces ?? 0}</strong> | Cụm sẵn sàng (>= ${pending.min_cluster_size ?? 3}): <strong class="text-indigo-300">${pending.ready_count ?? 0}</strong></div>
       </div>
       <div class="space-y-1">
         <div class="text-[11px] font-medium text-slate-400">Các cụm intent hiện có</div>
         <div class="rounded-xl border border-white/[0.08] bg-[#0f1013] p-2.5">${clusterRows}</div>
       </div>
       <div class="flex flex-wrap items-center justify-between gap-2 pt-1">
         <span id="sleepRunResultMsg" class="text-[11px] text-slate-400"></span>
         <div class="flex items-center gap-2">
           <button type="button" id="triggerLingerSleepNowBtn" onclick="triggerLingerSleepNow()" class="rounded-full bg-cyan-600/85 hover:bg-cyan-500 px-3.5 py-1.5 text-xs font-medium text-white transition">Chạy Linger Sleep</button>
           <button type="button" id="triggerSleepNowBtn" onclick="triggerSleepNow()" class="rounded-full bg-indigo-600 hover:bg-indigo-500 px-3.5 py-1.5 text-xs font-medium text-white transition">Kích hoạt Pha Ngủ ngay</button>
         </div>
       </div>
     </div>`
  );
}

window.triggerSleepNow = async function () {
  const btn = document.getElementById("triggerSleepNowBtn");
  const msg = document.getElementById("sleepRunResultMsg");
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = "Đang chạy Pha Ngủ...";
  try {
    const res = await fetch("/api/v1/sleep", { method: "POST", headers: apiHeaders() });
    const d = await res.json().catch(() => ({}));
    if (res.ok) {
      if (msg) msg.textContent = `Xong: ${d.status} | Tool mới: ${(d.consolidated_tools || []).length} | Đã xử lý: ${d.traces_processed ?? 0}`;
      await renderSleepPanelModal();
    } else if (msg) {
      msg.textContent = d.detail || `Lỗi HTTP ${res.status}`;
    }
  } catch (e) {
    if (msg) msg.textContent = `Lỗi: ${e.message}`;
  } finally {
    if (btn) btn.disabled = false;
  }
};

window.triggerLingerSleepNow = async function () {
  const btn = document.getElementById("triggerLingerSleepNowBtn");
  const msg = document.getElementById("sleepRunResultMsg");
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = "Đang tổng hợp Wiki, Dreaming & Digest...";
  try {
    const res = await fetch("/api/v1/sleep/linger", { method: "POST", headers: apiHeaders() });
    const d = await res.json().catch(() => ({}));
    if (res.ok) {
      const wikiCnt = (d.wiki && d.wiki.pages_written) || 0;
      const ruleCnt = (d.dreaming && d.dreaming.rules_updated) || 0;
      if (msg) msg.textContent = `Linger Sleep xong: +${wikiCnt} wiki, +${ruleCnt} rules.`;
    } else if (msg) {
      msg.textContent = d.detail || `Lỗi HTTP ${res.status}`;
    }
  } catch (e) {
    if (msg) msg.textContent = `Lỗi: ${e.message}`;
  } finally {
    if (btn) btn.disabled = false;
  }
};

async function renderToolsTracesPanelModal() {
  const [toolsRes, tracesRes, skillsRes] = await Promise.all([
    fetch("/api/v1/tools", { headers: apiHeaders() }),
    fetch("/api/v1/traces", { headers: apiHeaders() }),
    fetch("/api/v1/skills", { headers: apiHeaders() }),
  ]);
  if (toolsRes.status === 401 || tracesRes.status === 401 || skillsRes.status === 401) {
    openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
    return;
  }
  const tools = toolsRes.ok ? await toolsRes.json() : [];
  const traces = tracesRes.ok ? await tracesRes.json() : [];
  const skillsData = skillsRes.ok ? await skillsRes.json() : { skills: [] };
  const skills = Array.isArray(skillsData.skills) ? skillsData.skills : [];
  const skillRows = skills.length
    ? skills.map((sk) => `
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-2.5">
          <div class="flex items-center justify-between gap-2">
            <span class="font-mono text-cyan-300 font-medium">${escapeHtml(sk.name)}</span>
            <span class="text-[10px] text-slate-400">Priority ${sk.priority ?? 1}</span>
          </div>
          <div class="text-[11px] text-slate-300 mt-0.5">${escapeHtml(sk.description || "")}</div>
        </div>`).join("")
    : `<p class="text-xs text-slate-400">Không có Linger skill nào.</p>`;
  const toolRows = tools.length
    ? tools.map((t) => `
        <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-2.5 flex items-start justify-between gap-2">
          <div class="min-w-0">
            <div class="font-mono text-emerald-300 font-medium truncate">${escapeHtml(t.tool_name)}</div>
            <div class="text-[11px] text-slate-400 mt-0.5">${escapeHtml(t.description || "")}</div>
          </div>
          <span class="shrink-0 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] text-emerald-300">${t.security_verified ? "AST ✓" : "Chưa duyệt"}</span>
        </div>`).join("")
    : `<p class="text-xs text-slate-400">Chưa có công cụ nào được hợp nhất.</p>`;

  const traceRows = traces.length
    ? traces.slice(0, 12).map((tr) => `
        <div class="rounded-lg border border-white/[0.06] bg-[#0f1013] p-2 text-[11px]">
          <div class="font-mono text-sky-300">${escapeHtml(tr.intent_signature)}</div>
          <div class="text-slate-300 truncate mt-0.5">${escapeHtml(tr.masked_query)}</div>
        </div>`).join("")
    : `<p class="text-xs text-slate-400">Không có wake trace chờ xử lý.</p>`;

  openPanelModal(
    `Công cụ (${tools.length}), Skills (${skills.length}) & Traces (${traces.length})`,
    `<div class="space-y-4 text-xs">
       <div>
         <div class="text-[11px] font-medium text-slate-400 mb-1.5">Linger Domain Skills (SkillRouter chọn <= 2/lượt)</div>
         <div class="space-y-1.5">${skillRows}</div>
       </div>
       <div>
         <div class="text-[11px] font-medium text-slate-400 mb-1.5">Consolidated Tools (data/tool_registry)</div>
         <div class="space-y-1.5">${toolRows}</div>
       </div>
       <div>
         <div class="text-[11px] font-medium text-slate-400 mb-1.5">Wake Traces đang chờ Sleep (${traces.length})</div>
         <div class="space-y-1.5">${traceRows}</div>
       </div>
     </div>`
  );
}

function renderImportIcsPanelModal() {
  openPanelModal(
    "Nhập Thời khóa biểu (.ics / RFC 5545)",
    `<form onsubmit="submitImportIcs(event)" class="space-y-3 text-xs">
       <p class="text-slate-300 leading-relaxed">Chọn file <code>.ics</code> (Google Calendar / Outlook / Cổng sinh viên) hoặc dán nội dung <code>BEGIN:VCALENDAR</code> trực tiếp. Hỗ trợ đầy đủ lịch lặp hàng tuần <code>RRULE:FREQ=WEEKLY</code>.</p>
       <div class="flex items-center justify-between gap-2">
         <label class="cursor-pointer rounded-full bg-white/[0.08] hover:bg-white/[0.14] px-3 py-1.5 text-xs text-slate-100 transition">
           Chọn tệp .ics
           <input id="icsFileInput" type="file" accept=".ics,text/calendar" class="hidden" onchange="loadIcsFileIntoTextarea(this)" />
         </label>
         <label class="inline-flex items-center gap-1.5 text-slate-300">
           <input id="icsMergeCheckbox" type="checkbox" checked class="rounded border-white/20 bg-[#0f1013]" />
           <span>Gộp với lịch hiện có</span>
         </label>
       </div>
       <textarea id="icsTextInput" rows="7" required placeholder="BEGIN:VCALENDAR&#10;...&#10;END:VCALENDAR" class="w-full rounded-xl border border-white/[0.1] bg-[#0f1013] p-3 font-mono text-[11px] text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-400/60"></textarea>
       <div class="flex items-center justify-between gap-2">
         <span id="icsImportStatus" class="text-[11px] text-slate-400"></span>
         <button type="submit" class="rounded-full bg-sky-600 hover:bg-sky-500 px-4 py-1.5 text-xs font-medium text-white transition">Nhập lịch học</button>
       </div>
     </form>`
  );
}

window.loadIcsFileIntoTextarea = async function (input) {
  const f = input && input.files && input.files[0];
  if (!f) return;
  const txt = await f.text();
  const area = document.getElementById("icsTextInput");
  if (area) area.value = txt;
};

window.submitImportIcs = async function (ev) {
  ev.preventDefault();
  const area = document.getElementById("icsTextInput");
  const mergeCb = document.getElementById("icsMergeCheckbox");
  const statusEl = document.getElementById("icsImportStatus");
  const icsText = area ? area.value.trim() : "";
  if (!icsText) return;
  if (statusEl) {
    statusEl.className = "text-[11px] text-sky-300";
    statusEl.textContent = "Đang phân tích và lưu lịch học...";
  }
  try {
    const res = await fetch("/api/v1/schedule/import-ics", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ ics_text: icsText, merge: mergeCb ? mergeCb.checked : true }),
    });
    const d = await res.json().catch(() => ({}));
    if (res.status === 401) {
      openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
      return;
    }
    if (res.ok) {
      if (statusEl) {
        statusEl.className = "text-[11px] text-emerald-300";
        statusEl.textContent = `Đã đọc ${d.imported_events} buổi, thêm mới ${d.newly_added} buổi (tổng ${d.total_schedule_rows} buổi).`;
      }
    } else if (statusEl) {
      statusEl.className = "text-[11px] text-rose-300";
      statusEl.textContent = d.detail || `Lỗi HTTP ${res.status}`;
    }
  } catch (e) {
    if (statusEl) {
      statusEl.className = "text-[11px] text-rose-300";
      statusEl.textContent = `Lỗi nhập lịch: ${e.message}`;
    }
  }
};

const openSleepPanelBtn = document.getElementById("openSleepPanelBtn");
if (openSleepPanelBtn) openSleepPanelBtn.addEventListener("click", renderSleepPanelModal);
const openToolsTracesBtn = document.getElementById("openToolsTracesBtn");
if (openToolsTracesBtn) openToolsTracesBtn.addEventListener("click", renderToolsTracesPanelModal);
const openImportIcsBtn = document.getElementById("openImportIcsBtn");
if (openImportIcsBtn) openImportIcsBtn.addEventListener("click", renderImportIcsPanelModal);

document.getElementById("refreshBooksBtn").addEventListener("click", async () => {
  await fetch("/api/v1/books/reindex", { method: "POST", headers: apiHeaders() });
  await loadSidebarMetadata();
});

document.getElementById("openSettingsPanelBtn").addEventListener("click", async () => {
  const res = await fetch("/api/v1/health");
  const h = res.ok ? await res.json() : {};
  const st = h.scheduler_stats || {};
  openPanelModal(
    "Cài đặt & Trạng thái hệ thống",
    `<div class="space-y-2.5 text-xs">
       <div class="rounded-xl border border-white/[0.08] bg-white/[0.03] p-3 space-y-1">
         <div>Trạng thái: <strong class="text-emerald-400">${escapeHtml(h.status || "healthy")}</strong></div>
         <div>Phiên bản: <strong class="text-white">${escapeHtml(h.version || "3.2.0")}</strong> | Domain Skills: <strong class="text-cyan-300">${h.active_skills_count ?? 5}</strong></div>
         <div>Công cụ đã hợp nhất: <strong class="text-white">${h.consolidated_tools_count ?? 0}</strong> | Phê duyệt chờ: <strong class="text-amber-300">${h.pending_approvals_count ?? 0}</strong></div>
         <div>Wake traces chờ Sleep: <strong class="text-white">${h.pending_traces_count ?? 0}</strong></div>
         <div>Mô hình Ollama chính: <code class="text-sky-300">${escapeHtml(h.model_name || "")}</code></div>
         <div>GPU VRAM Scheduler: <span class="text-slate-300">${st.busy ? "Đang bận" : "Rảnh"} • Hoàn tất: ${st.total_completed ?? 0} • Nhường Priority: ${st.total_preemptions ?? 0}</span></div>
       </div>
       <div class="space-y-1.5">
         <label for="apiKeySettingInput" class="block text-slate-400">X-API-Key cục bộ</label>
         <div class="flex gap-2">
           <input id="apiKeySettingInput" type="password" value="${escapeHtml(API_KEY)}" class="flex-1 rounded-xl border border-white/[0.1] bg-[#0f1013] px-3 py-1.5 text-xs text-white" />
           <button type="button" onclick="saveApiKeySetting()" class="rounded-xl bg-blue-600 hover:bg-blue-500 px-3 py-1.5 text-xs font-medium text-white">Lưu</button>
         </div>
       </div>
     </div>`
  );
});

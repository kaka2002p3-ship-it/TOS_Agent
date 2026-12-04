/* Chat Streaming, Markdown Formatting, Conversation History, Drawer & Voice STT */
function generateConversationId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return `conv_${window.crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
  }
  return `conv_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function setActiveConversationId(convId) {
  activeConversationId = convId || null;
  localStorage.setItem(CONV_STORAGE_KEY, activeConversationId || "__new__");
}

function setLayoutMode(isHero) {
  inHeroMode = isHero;
  if (isHero) {
    heroSection.classList.remove("hidden");
    chatScrollArea.classList.add("hidden");
    heroModePills.classList.remove("hidden");
    if (composerUnit.parentElement !== heroComposerMount) {
      heroComposerMount.appendChild(composerUnit);
    }
    activeConvTitle.textContent = "TOS Assistant";
  } else {
    heroSection.classList.add("hidden");
    chatScrollArea.classList.remove("hidden");
    heroModePills.classList.add("hidden");
    if (composerUnit.parentElement !== bottomComposerMount) {
      bottomComposerMount.appendChild(composerUnit);
    }
  }
}

function formatInlineText(raw) {
  const tokens = [];
  let text = String(raw ?? "");

  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    const id = `@@CODE_${tokens.length}@@`;
    tokens.push(`<code class="rounded bg-white/[0.08] border border-white/[0.1] px-1.5 py-0.5 font-mono text-[12px] text-sky-300">${escapeHtml(code)}</code>`);
    return id;
  });

  text = text.replace(/(https?:\/\/[^\s"'<>()]+)/g, (url) => {
    const id = `@@URL_${tokens.length}@@`;
    const safeUrl = escapeHtml(url);
    const label = url.includes("meet.google.com") ? `Mở Google Meet (${safeUrl})` : safeUrl;
    tokens.push(`<a href="${safeUrl}" target="_blank" rel="noopener noreferrer" class="text-sky-400 underline decoration-sky-400/50 hover:text-sky-300 break-all">${label}</a>`);
    return id;
  });

  text = text.replace(/\[([^\[\]\n]{4,160})\]/g, (full, inner) => {
    if (!inner.includes(" - ") && !inner.includes("Trang ")) return full;
    const id = `@@CIT_${tokens.length}@@`;
    const safeCit = escapeHtml(inner).replace(/"/g, "&quot;");
    tokens.push(`<button type="button" onclick="openBookFromCitation(this)" data-cit="${safeCit}" title="Bấm để mở đúng trang sách" class="inline-flex items-center gap-1 rounded-md bg-blue-500/15 hover:bg-blue-500/30 border border-blue-400/30 px-1.5 py-0.5 text-[11px] font-medium text-blue-200 align-baseline transition cursor-pointer">${escapeHtml(inner)}</button>`);
    return id;
  });

  let html = escapeHtml(text);
  html = html.replace(/(\(\d+\.\d+\))/g, '<span class="rounded bg-amber-500/15 border border-amber-400/25 px-1 py-0.5 font-mono text-[11px] text-amber-200">$1</span>');
  html = html.replace(/(∑\([^)\n]+\)|\[Q1[^\n\]]+IQR[^\n\]]*\])/g, '<code class="rounded bg-emerald-500/10 border border-emerald-400/25 px-1.5 py-0.5 font-mono text-[12px] text-emerald-200">$1</code>');
  html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong class="font-semibold text-white">$1</strong>');
  html = html.replace(/@@(?:CODE|URL|CIT)_(\d+)@@/g, (_, idx) => tokens[Number(idx)] || "");
  return html;
}

function formatReplyHtml(rawText) {
  let cleaned = String(rawText ?? "")
    .replace(/^\[(?:1-Step Tool|Memory Follow-up):\s*[^\]]+\]\s*/i, "")
    .replace(/:\s+1\)\s+/g, ":\n1) ")
    .replace(/;\s+(?=\d+\)\s+)/g, "\n");

  const parts = cleaned.split(/(```[\s\S]*?```)/g);
  return parts.map((part) => {
    if (part.startsWith("```") && part.endsWith("```")) {
      const inner = part.slice(3, -3);
      const firstNl = inner.indexOf("\n");
      const lang = firstNl > -1 ? inner.slice(0, firstNl).trim() : "";
      const code = firstNl > -1 ? inner.slice(firstNl + 1) : inner;
      const langLabel = escapeHtml(lang || "code");
      const safeCode = escapeHtml(code.trimEnd());
      return `
        <div class="my-2.5 overflow-hidden rounded-xl border border-white/[0.08] bg-[#141518]">
          <div class="flex items-center justify-between px-3 py-1.5 border-b border-white/[0.07] bg-white/[0.03] text-[11px] text-slate-400">
            <span class="font-mono uppercase tracking-wider">${langLabel}</span>
            <button type="button" onclick="copyText(this)" data-copy="${safeCode.replace(/"/g, "&quot;")}" class="hover:text-white transition">Sao chép</button>
          </div>
          <pre class="overflow-x-auto p-3 text-xs font-mono text-emerald-300 leading-relaxed"><code>${safeCode}</code></pre>
        </div>`;
    }
    return `<div class="whitespace-pre-wrap leading-relaxed">${formatInlineText(part)}</div>`;
  }).join("");
}

const timeFmt = new Intl.DateTimeFormat("vi-VN", { hour: "2-digit", minute: "2-digit" });
function formatShortTime(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  return Number.isNaN(dt.getTime()) ? "" : timeFmt.format(dt);
}

function setBusy(busy) {
  sendBtn.disabled = busy;
  statusText.textContent = busy ? "Đang xử lý..." : "Sẵn sàng";
  statusDot.className = busy
    ? "h-2 w-2 rounded-full bg-amber-400 animate-pulse"
    : "h-2 w-2 rounded-full bg-emerald-400";
}

function appendTypingBubble() {
  const wrapper = document.createElement("div");
  wrapper.className = "flex items-start gap-3 msg-enter";
  wrapper.innerHTML = `
    <div class="shrink-0 mt-0.5 h-7 w-7 rounded-full bg-blue-500/15 border border-blue-400/25 flex items-center justify-center text-xs font-bold text-blue-300">✦</div>
    <div class="rounded-2xl px-3 py-2 flex items-center gap-1.5">
      <span class="h-2 w-2 rounded-full bg-blue-400 dot-1"></span>
      <span class="h-2 w-2 rounded-full bg-blue-400 dot-2"></span>
      <span class="h-2 w-2 rounded-full bg-blue-400 dot-3"></span>
    </div>`;
  chatMessages.appendChild(wrapper);
  chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
  return wrapper;
}

function renderThinkingDetailsHtml(thinkingText, isActive = false) {
  const clean = String(thinkingText || "").trim();
  if (!clean && !isActive) return "";
  const indicator = isActive
    ? `<span data-thinking-dot class="h-2 w-2 rounded-full bg-indigo-400 animate-pulse shrink-0"></span>`
    : `<svg data-thinking-icon class="w-3.5 h-3.5 text-indigo-300 shrink-0" fill="none" stroke="currentColor" stroke-width="1.9" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M9.75 3.104v5.714a2.25 2.25 0 01-.659 1.591L5 14.5M9.75 3.104c-.251.023-.501.05-.75.082m.75-.082a24.301 24.301 0 014.5 0m0 0v5.714c0 .597.237 1.17.659 1.591L19.8 15.3M14.25 3.104c.251.023.501.05.75.082M19.8 15.3l-1.57.393A9.065 9.065 0 0112 15a9.065 9.065 0 00-6.23-.693L5 14.5m14.8.8l1.402 1.402c1.232 1.232.65 3.318-1.067 3.611A48.309 48.309 0 0112 21c-2.773 0-5.491-.235-8.135-.687-1.718-.293-2.3-2.379-1.067-3.61L5 14.5" /></svg>`;
  const label = isActive ? "Đang suy nghĩ..." : "Quá trình suy nghĩ";
  return `
    <details data-thinking-details class="mb-2.5 rounded-xl border border-indigo-400/20 bg-indigo-500/[0.06] overflow-hidden" ${isActive ? "open" : ""}>
      <summary data-thinking-summary class="cursor-pointer select-none px-3 py-2 flex items-center gap-2 text-xs font-medium text-indigo-300/90 hover:text-indigo-200 transition">
        ${indicator}
        <span data-thinking-label>${label}</span>
      </summary>
      <div data-thinking-content class="px-3.5 pb-3 pt-2 border-t border-white/[0.06] text-[12.5px] leading-relaxed text-slate-400 whitespace-pre-wrap">${escapeHtml(clean)}</div>
    </details>`;
}

function appendMessage(role, content, meta = null, scrollBottom = true) {
  if (inHeroMode) setLayoutMode(false);

  const wrapper = document.createElement("div");
  if (role === "user") {
    wrapper.className = "flex justify-end msg-enter";
    wrapper.innerHTML = `
      <div class="max-w-[82%] rounded-2xl rounded-tr-sm bg-[#282a2f] border border-white/[0.06] px-4 py-2.5 text-sm text-slate-100 whitespace-pre-wrap leading-relaxed">
        ${escapeHtml(content)}
      </div>`;
  } else {
    const isError = meta && meta.error;
    const isMemory = String(content || "").startsWith("[Memory Follow-up:");
    const hasThinking = Boolean(meta && meta.thinking);
    const thinkingHtml = hasThinking ? renderThinkingDetailsHtml(meta.thinking, false) : "";
    const rawToolUsed = meta && meta.tool_used ? String(meta.tool_used) : "ReAct";
    const isLlmVerified = rawToolUsed.endsWith("+llm_check");
    const toolLabel = escapeHtml(isLlmVerified ? rawToolUsed.slice(0, -"+llm_check".length) : rawToolUsed);
    const verifiedBadge = isLlmVerified
      ? `<span class="rounded bg-emerald-500/15 border border-emerald-400/25 px-1.5 py-0.5 text-[10px] text-emerald-300">LLM Verified</span>`
      : "";
    const thinkingBadge = hasThinking
      ? `<span class="rounded bg-indigo-500/15 border border-indigo-400/25 px-1.5 py-0.5 text-[10px] text-indigo-300">Thinking</span>`
      : "";
    const memoryBadge = isMemory
      ? `<span class="rounded bg-violet-500/15 border border-violet-400/25 px-1.5 py-0.5 text-[10px] text-violet-300">Memory</span>`
      : "";
    const latencyPart = meta && typeof meta.latency_ms === "number" && meta.latency_ms > 0
      ? `<span>• ${meta.latency_ms} ms</span>`
      : "";
    const timePart = meta && meta.timestamp
      ? `<span>• ${escapeHtml(formatShortTime(meta.timestamp))}</span>`
      : "";
    const safeRaw = escapeHtml(String(content ?? "").replace(/^\[(?:1-Step Tool|Memory Follow-up):\s*[^\]]+\]\s*/i, ""));
    const metaLine =
      meta && !isError
        ? `<div class="mt-2 pt-1.5 border-t border-white/[0.06] flex items-center justify-between gap-3 text-[11px] text-slate-500">
             <div class="flex items-center gap-1.5 flex-wrap">
               <span class="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">${toolLabel}</span>
               ${verifiedBadge}
               ${thinkingBadge}
               ${memoryBadge}
               ${latencyPart}
               ${timePart}
             </div>
             <button type="button" onclick="copyText(this)" data-copy="${safeRaw.replace(/"/g, "&quot;")}" class="text-[11px] text-slate-500 hover:text-slate-200 transition">Chép</button>
           </div>`
        : "";

    wrapper.className = "flex items-start gap-3 msg-enter";
    wrapper.innerHTML = `
      <div class="shrink-0 mt-0.5 h-7 w-7 rounded-full bg-blue-500/15 border border-blue-400/25 flex items-center justify-center text-xs font-bold text-blue-300">✦</div>
      <div class="flex-1 min-w-0 text-sm ${isError ? "text-rose-300 bg-rose-950/50 border border-rose-700/60 rounded-2xl px-4 py-3" : "text-slate-100 pt-0.5"}">
        ${thinkingHtml}
        ${formatReplyHtml(content)}
        ${metaLine}
      </div>`;
  }
  chatMessages.appendChild(wrapper);
  if (scrollBottom) {
    chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
  }
  return wrapper;
}

function createStreamingAssistantBubble() {
  if (inHeroMode) setLayoutMode(false);
  const wrapper = document.createElement("div");
  wrapper.className = "flex items-start gap-3 msg-enter";
  wrapper.innerHTML = `
    <div class="shrink-0 mt-0.5 h-7 w-7 rounded-full bg-blue-500/15 border border-blue-400/25 flex items-center justify-center text-xs font-bold text-blue-300">✦</div>
    <div class="flex-1 min-w-0 text-sm text-slate-100 pt-0.5">
      <div data-stream-thinking class="hidden"></div>
      <div data-stream-body></div>
      <div data-stream-meta class="hidden mt-2 pt-1.5 border-t border-white/[0.06] flex items-center justify-between gap-3 text-[11px] text-slate-500"></div>
    </div>`;
  chatMessages.appendChild(wrapper);
  const thinkingEl = wrapper.querySelector("[data-stream-thinking]");
  const bodyEl = wrapper.querySelector("[data-stream-body]");
  const metaEl = wrapper.querySelector("[data-stream-meta]");
  let accThinking = "";
  let accText = "";
  let thinkingCollapsed = false;
  let userToggledThinking = false;
  let autoUpdatingThinking = false;

  function ensureThinkingBox(isActive) {
    if (!thinkingEl.querySelector("[data-thinking-details]")) {
      thinkingEl.innerHTML = renderThinkingDetailsHtml(accThinking, isActive);
      thinkingEl.classList.remove("hidden");
      const details = thinkingEl.querySelector("[data-thinking-details]");
      if (details) {
        details.addEventListener("toggle", () => {
          if (!autoUpdatingThinking) {
            userToggledThinking = true;
          }
        });
      }
    }
  }

  function markThinkingComplete(finalThinkingText = null) {
    if (finalThinkingText !== null) {
      accThinking = String(finalThinkingText || "").trim();
    }
    if (!accThinking) return;
    ensureThinkingBox(false);
    const contentNode = thinkingEl.querySelector("[data-thinking-content]");
    if (contentNode) contentNode.textContent = accThinking;
    const labelNode = thinkingEl.querySelector("[data-thinking-label]");
    if (labelNode) labelNode.textContent = "Đã suy nghĩ xong — bấm để xem quá trình suy luận";
    const dotNode = thinkingEl.querySelector("[data-thinking-dot]");
    if (dotNode) {
      dotNode.className = "h-2 w-2 rounded-full bg-indigo-400/70 shrink-0";
    }
    const details = thinkingEl.querySelector("[data-thinking-details]");
    if (details && !thinkingCollapsed && !userToggledThinking) {
      autoUpdatingThinking = true;
      details.open = false;
      autoUpdatingThinking = false;
      thinkingCollapsed = true;
    }
  }

  return {
    appendThinking(chunk) {
      accThinking += String(chunk || "");
      ensureThinkingBox(true);
      const contentNode = thinkingEl.querySelector("[data-thinking-content]");
      if (contentNode) contentNode.textContent = accThinking;
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    },
    appendDelta(chunk) {
      if (accThinking && !thinkingCollapsed) {
        markThinkingComplete();
      }
      accText += String(chunk || "");
      bodyEl.innerHTML = formatReplyHtml(accText);
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    },
    finalize(finalData) {
      const finalThinking = finalData && finalData.thinking ? String(finalData.thinking).trim() : accThinking.trim();
      if (finalThinking) {
        markThinkingComplete(finalThinking);
      }
      const finalText = String((finalData && finalData.reply) || accText);
      bodyEl.innerHTML = formatReplyHtml(finalText);
      const isMemory = finalText.startsWith("[Memory Follow-up:");
      const hasThinking = Boolean(finalThinking);
      const rawToolUsed = finalData && finalData.tool_used ? String(finalData.tool_used) : "ReAct";
      const isLlmVerified = rawToolUsed.endsWith("+llm_check");
      const toolLabel = escapeHtml(isLlmVerified ? rawToolUsed.slice(0, -"+llm_check".length) : rawToolUsed);
      const verifiedBadge = isLlmVerified
        ? `<span class="rounded bg-emerald-500/15 border border-emerald-400/25 px-1.5 py-0.5 text-[10px] text-emerald-300">LLM Verified</span>`
        : "";
      const thinkingBadge = hasThinking
        ? `<span class="rounded bg-indigo-500/15 border border-indigo-400/25 px-1.5 py-0.5 text-[10px] text-indigo-300">Thinking</span>`
        : "";
      const memoryBadge = isMemory
        ? `<span class="rounded bg-violet-500/15 border border-violet-400/25 px-1.5 py-0.5 text-[10px] text-violet-300">Memory</span>`
        : "";
      const latencyPart =
        finalData && typeof finalData.latency_ms === "number" && finalData.latency_ms > 0
          ? `<span>• ${finalData.latency_ms} ms</span>`
          : "";
      const timePart = `<span>• ${escapeHtml(formatShortTime(new Date().toISOString()))}</span>`;
      const safeRaw = escapeHtml(finalText.replace(/^\[(?:1-Step Tool|Memory Follow-up):\s*[^\]]+\]\s*/i, ""));
      metaEl.innerHTML = `
        <div class="flex items-center gap-1.5 flex-wrap">
          <span class="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">${toolLabel}</span>
          ${verifiedBadge}
          ${thinkingBadge}
          ${memoryBadge}
          ${latencyPart}
          ${timePart}
        </div>
        <button type="button" onclick="copyText(this)" data-copy="${safeRaw.replace(/"/g, "&quot;")}" class="text-[11px] text-slate-500 hover:text-slate-200 transition">Chép</button>`;
      metaEl.classList.remove("hidden");
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    },
    remove() {
      wrapper.remove();
    },
  };
}

function updateHistoryCountUi(count) {
  historyFooterCount.textContent = `${count}`;
  if (count > 0 && !desktopMedia.matches) {
    historyCountBadge.textContent = String(count);
    historyCountBadge.classList.remove("hidden");
  } else {
    historyCountBadge.classList.add("hidden");
  }
}

function renderConversationList(conversations) {
  historyList.innerHTML = "";
  if (!conversations || conversations.length === 0) {
    historyList.innerHTML = `<div class="px-3 py-4 text-xs text-slate-500">Chưa có cuộc trò chuyện nào.</div>`;
    return;
  }

  for (const conv of conversations) {
    const isActive = conv.conversation_id === activeConversationId;
    const isConfirming = conv.conversation_id === pendingDeleteConvId;

    const row = document.createElement("div");
    row.className = isActive
      ? "group flex items-center gap-1 rounded-xl bg-white/[0.1] px-2.5 py-1.5 text-white transition"
      : "group flex items-center gap-1 rounded-xl hover:bg-white/[0.06] px-2.5 py-1.5 text-slate-300 hover:text-white transition";

    if (editingConvId === conv.conversation_id) {
      const inp = document.createElement("input");
      inp.type = "text";
      inp.value = conv.title || "";
      inp.className = "flex-1 min-w-0 rounded-lg border border-blue-400/60 bg-[#0f1013] px-2 py-0.5 text-xs text-white focus:outline-none";
      const commitRename = async () => {
        const nextTitle = inp.value.trim();
        editingConvId = null;
        if (nextTitle && nextTitle !== conv.title) {
          await renameConversation(conv.conversation_id, nextTitle);
        } else {
          renderConversationList(cachedConversations);
        }
      };
      inp.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          commitRename();
        } else if (ev.key === "Escape") {
          editingConvId = null;
          renderConversationList(cachedConversations);
        }
      });
      inp.addEventListener("blur", commitRename);
      row.appendChild(inp);
      historyList.appendChild(row);
      setTimeout(() => { inp.focus(); inp.select(); }, 0);
      continue;
    }

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "flex-1 min-w-0 text-left text-[13px] truncate py-0.5";
    openBtn.title = conv.title || "Cuộc hội thoại";
    openBtn.textContent = conv.title || "Cuộc hội thoại";
    openBtn.addEventListener("click", () => loadConversation(conv.conversation_id));

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.setAttribute("aria-label", `Đổi tên hội thoại ${conv.title || ""}`);
    renameBtn.title = "Đổi tên";
    renameBtn.className = "shrink-0 h-6 w-6 inline-flex items-center justify-center rounded-md text-slate-500 hover:text-slate-200 hover:bg-white/[0.08] opacity-0 group-hover:opacity-100 focus:opacity-100 transition";
    renameBtn.innerHTML = `<svg class="w-3 h-3" fill="none" stroke="currentColor" stroke-width="1.9" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M16.862 4.487l1.687-1.688a1.875 1.875 0 112.652 2.652L6.832 19.82a4.5 4.5 0 01-1.897 1.13l-2.685.8.8-2.685a4.5 4.5 0 011.13-1.897L16.863 4.487z" /></svg>`;
    renameBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      editingConvId = conv.conversation_id;
      renderConversationList(cachedConversations);
    });

    const pinBtn = document.createElement("button");
    pinBtn.type = "button";
    pinBtn.setAttribute("aria-label", conv.pinned ? "Bỏ ghim hội thoại" : "Ghim hội thoại");
    pinBtn.title = conv.pinned ? "Bỏ ghim" : "Ghim lên đầu";
    pinBtn.className = conv.pinned
      ? "shrink-0 h-6 w-6 inline-flex items-center justify-center rounded-md text-blue-400 hover:bg-white/[0.08] transition"
      : "shrink-0 h-6 w-6 inline-flex items-center justify-center rounded-md text-slate-500 hover:text-slate-200 hover:bg-white/[0.08] opacity-0 group-hover:opacity-100 focus:opacity-100 transition";
    pinBtn.innerHTML = `<svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="${conv.pinned ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M16 3l5 5-3 3-1 6-4-4-5 5-2-2 5-5-4-4 6-1 3-3z" /></svg>`;
    pinBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      togglePin(conv.conversation_id);
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.setAttribute("aria-label", `Xóa hội thoại ${conv.title || ""}`);
    delBtn.className = isConfirming
      ? "shrink-0 rounded-md bg-rose-600/90 hover:bg-rose-500 px-1.5 py-0.5 text-[10px] font-medium text-white transition"
      : "shrink-0 h-6 w-6 inline-flex items-center justify-center rounded-md text-slate-500 hover:text-rose-400 hover:bg-white/[0.08] opacity-0 group-hover:opacity-100 focus:opacity-100 transition";
    delBtn.innerHTML = isConfirming
      ? "Xóa?"
      : `<svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="1.9" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" /></svg>`;
    delBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      handleDeleteClick(conv.conversation_id);
    });

    row.appendChild(openBtn);
    row.appendChild(renameBtn);
    row.appendChild(pinBtn);
    row.appendChild(delBtn);
    historyList.appendChild(row);
  }
}

function renderSidebarBooks(books) {
  cachedBooks = Array.isArray(books) ? books : [];
  if (!cachedBooks.length) {
    sidebarBooksList.innerHTML = `<div class="px-3 py-1.5 text-xs text-slate-500">Chưa có giáo trình nào.</div>`;
    return;
  }
  sidebarBooksList.innerHTML = "";
  for (const b of cachedBooks) {
    const title = b.book_title || b.file_name || "Sách";
    const row = document.createElement("div");
    row.className = "group flex items-center gap-1 rounded-xl hover:bg-white/[0.06] px-2.5 py-1 text-[13px] text-slate-300 hover:text-white transition";

    const askBtn = document.createElement("button");
    askBtn.type = "button";
    askBtn.className = "flex-1 min-w-0 flex items-center gap-2.5 text-left py-0.5";
    askBtn.innerHTML = `
      <svg class="w-4 h-4 text-slate-400 shrink-0" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24" aria-hidden="true">
        <path stroke-linecap="round" stroke-linejoin="round" d="M6 4h11a1 1 0 011 1v14a1 1 0 01-1 1H6a2 2 0 01-2-2V6a2 2 0 012-2zm0 0v14" />
      </svg>
      <span class="truncate flex-1">${escapeHtml(title)}</span>`;
    askBtn.addEventListener("click", () => {
      const prompt = title.toLowerCase().includes("hoc may")
        ? "chi tiết về chương 1 sách học máy"
        : `Trong sách "${title}" trình bày nội dung chính nào?`;
      if (!desktopMedia.matches) closeDrawer();
      sendQuery(prompt);
    });

    const viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.setAttribute("aria-label", `Xem sách ${title}`);
    viewBtn.title = "Mở đọc sách";
    viewBtn.className = "shrink-0 h-6 w-6 inline-flex items-center justify-center rounded-md text-slate-400 hover:text-blue-300 hover:bg-white/[0.08] opacity-75 sm:opacity-0 sm:group-hover:opacity-100 focus:opacity-100 transition";
    viewBtn.innerHTML = `<svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="1.9" viewBox="0 0 24 24" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M2.25 12s3.75-6.75 9.75-6.75S21.75 12 21.75 12s-3.75 6.75-9.75 6.75S2.25 12 2.25 12z" /><circle cx="12" cy="12" r="2.75" /></svg>`;
    viewBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (typeof window.openBookViewer === "function") {
        window.openBookViewer(b.file_name, title);
      }
    });

    row.appendChild(askBtn);
    row.appendChild(viewBtn);
    sidebarBooksList.appendChild(row);
  }
}

async function loadSidebarMetadata() {
  try {
    const [booksRes, memRes, healthRes] = await Promise.all([
      fetch("/api/v1/books", { headers: apiHeaders() }),
      fetch("/api/v1/memory", { headers: apiHeaders() }),
      fetch("/api/v1/health"),
    ]);
    if (booksRes.ok) {
      renderSidebarBooks(await booksRes.json());
    }
    if (memRes.ok) {
      const memData = await memRes.json();
      const ltms = Array.isArray(memData.long_term_memories) ? memData.long_term_memories : [];
      const nameFact = ltms.find((m) => m.fact_key === "user_name");
      if (nameFact && nameFact.fact_text) {
        const cleanName = nameFact.fact_text.replace(/^Tên của bạn là\s*/i, "").trim();
        if (cleanName) {
          sidebarUserName.textContent = cleanName;
          userAvatarBadge.textContent = cleanName.split(/\s+/).at(-1)[0].toUpperCase();
        }
      }
    }
    if (healthRes.ok) {
      const h = await healthRes.json();
      sidebarEngineTag.textContent = `${h.consolidated_tools_count || 0} tools • ${h.model_name || "Local"}`;
    }
  } catch (_) { }
}

async function loadConversationsList(search = "") {
  try {
    const params = new URLSearchParams({ device_name: DEVICE_NAME, limit: "60" });
    if (search.trim()) params.set("search", search.trim());
    const res = await fetch(`/api/v1/conversations?${params.toString()}`, { headers: apiHeaders() });
    if (!res.ok) return [];
    const data = await res.json();
    const items = Array.isArray(data.conversations) ? data.conversations : [];
    if (!search.trim()) {
      cachedConversations = items;
      updateHistoryCountUi(items.length);
    }
    renderConversationList(items);
    return items;
  } catch (_) {
    return [];
  }
}

async function loadConversation(convId, shouldCloseDrawer = true) {
  try {
    const res = await fetch(`/api/v1/conversations/${encodeURIComponent(convId)}`, { headers: apiHeaders() });
    if (!res.ok) return false;
    const conv = await res.json();
    setActiveConversationId(conv.conversation_id);

    chatMessages.innerHTML = "";
    setLayoutMode(false);
    activeConvTitle.textContent = conv.title || "Cuộc hội thoại";

    const msgs = Array.isArray(conv.messages) ? conv.messages : [];
    for (const m of msgs) {
      appendMessage("user", m.query, null, false);
      appendMessage(
        "assistant",
        m.reply,
        {
          tool_used: m.tool_used || (m.mode === "react_reasoning" ? "ReAct" : "consolidated_tool"),
          thinking: m.thinking || null,
          latency_ms: m.latency_ms,
          timestamp: m.timestamp,
        },
        false
      );
    }
    chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    renderConversationList(cachedConversations);
    if (shouldCloseDrawer && !desktopMedia.matches) closeDrawer();
    return true;
  } catch (_) {
    return false;
  }
}

async function renameConversation(convId, title) {
  try {
    const res = await fetch(`/api/v1/conversations/${encodeURIComponent(convId)}`, {
      method: "PATCH",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ title }),
    });
    if (res.ok) {
      if (activeConversationId === convId) activeConvTitle.textContent = title;
      await loadConversationsList(historySearchInput.value || "");
    }
  } catch (_) { }
}

async function togglePin(convId) {
  try {
    const res = await fetch(`/api/v1/conversations/${encodeURIComponent(convId)}/pin`, {
      method: "PATCH",
      headers: apiHeaders(),
    });
    if (res.ok) {
      await loadConversationsList(historySearchInput.value || "");
    }
  } catch (_) { }
}

async function handleDeleteClick(convId) {
  if (pendingDeleteConvId !== convId) {
    pendingDeleteConvId = convId;
    clearTimeout(pendingDeleteTimer);
    pendingDeleteTimer = setTimeout(() => {
      pendingDeleteConvId = null;
      renderConversationList(cachedConversations);
    }, 3000);
    renderConversationList(cachedConversations);
    return;
  }
  clearTimeout(pendingDeleteTimer);
  pendingDeleteConvId = null;
  try {
    const res = await fetch(`/api/v1/conversations/${encodeURIComponent(convId)}`, {
      method: "DELETE",
      headers: apiHeaders(),
    });
    if (res.ok) {
      if (activeConversationId === convId) {
        startNewConversation(false);
      }
      await loadConversationsList(historySearchInput.value || "");
    }
  } catch (_) { }
}

function startNewConversation(shouldCloseMobile = false) {
  setActiveConversationId(null);
  chatMessages.innerHTML = "";
  setLayoutMode(true);
  renderConversationList(cachedConversations);
  if (shouldCloseMobile && !desktopMedia.matches) closeDrawer();
  queryInput.focus();
}

/* Navigation Drawer & Persistent Sidebar Hybrid Logic */
function syncDrawerRole() {
  if (desktopMedia.matches) {
    if (historyDrawer.matches(":popover-open")) {
      historyDrawer.hidePopover();
    }
    historyDrawer.removeAttribute("role");
    historyDrawer.removeAttribute("aria-modal");
    mainWorkspace.inert = false;
    const expanded = !document.body.classList.contains("sidebar-collapsed");
    historyOpenBtn.setAttribute("aria-expanded", String(expanded));
  } else {
    historyDrawer.setAttribute("role", "dialog");
    historyOpenBtn.setAttribute("aria-expanded", String(historyDrawer.matches(":popover-open")));
  }
  updateHistoryCountUi(cachedConversations.length);
}

async function openDrawer() {
  if (desktopMedia.matches) {
    document.body.classList.remove("sidebar-collapsed");
    historyOpenBtn.setAttribute("aria-expanded", "true");
    return;
  }
  if (historyDrawer.matches(":popover-open")) return;
  isDrawerOpening = true;
  historyDrawer.showPopover();
  mainWorkspace.inert = true;
  historyDrawer.setAttribute("aria-modal", "true");

  if (!CSS.supports("scroll-initial-target", "nearest")) {
    historyScroller.scrollTo({ left: historyScroller.offsetWidth, behavior: "instant" });
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  }
  historyScroller.scrollTo({ left: 0, behavior: "auto" });
  setTimeout(() => { isDrawerOpening = false; }, 450);
}

function closeDrawer() {
  if (desktopMedia.matches) {
    document.body.classList.add("sidebar-collapsed");
    historyOpenBtn.setAttribute("aria-expanded", "false");
    return;
  }
  if (!historyDrawer.matches(":popover-open")) return;
  isDrawerOpening = false;
  historyScroller.scrollTo({ left: historyScroller.offsetWidth, behavior: "auto" });
}

function onDrawerClosed() {
  if (desktopMedia.matches) return;
  if (!historyDrawer.hasAttribute("aria-modal")) return;
  if (historyDrawer.matches(":popover-open")) {
    historyDrawer.hidePopover();
  }
  mainWorkspace.inert = false;
  historyDrawer.removeAttribute("aria-modal");
  historyOpenBtn.setAttribute("aria-expanded", "false");
  historyOpenBtn.focus();
}

const visibleThreshold = 1 / Math.max(window.innerWidth, 1);
const drawerObserver = new IntersectionObserver(
  (entries) => {
    if (desktopMedia.matches) return;
    const entry = entries.at(-1);
    if (!entry) return;
    if (entry.intersectionRatio === 1) {
      isDrawerOpening = false;
      historyOpenBtn.setAttribute("aria-expanded", "true");
    } else if (entry.intersectionRatio < visibleThreshold && !isDrawerOpening) {
      onDrawerClosed();
    }
  },
  { root: historyDrawer, threshold: [visibleThreshold, 1] }
);
drawerObserver.observe(historySheet);

if (!CSS.supports("animation-timeline: scroll()")) {
  historyScroller.addEventListener("scroll", () => {
    if (desktopMedia.matches) return;
    const width = historySheet.offsetWidth || 1;
    const ratio = Math.max(0, Math.min(1, 1 - historyScroller.scrollLeft / width));
    historyDrawer.style.setProperty("--drawer-backdrop", String(ratio));
  });
}

desktopMedia.addEventListener("change", syncDrawerRole);
syncDrawerRole();

historyOpenBtn.addEventListener("click", () => {
  if (desktopMedia.matches) {
    const collapsed = document.body.classList.toggle("sidebar-collapsed");
    historyOpenBtn.setAttribute("aria-expanded", String(!collapsed));
  } else {
    openDrawer();
  }
});
historyCloseBtn.addEventListener("click", closeDrawer);
historyDrawer.addEventListener("click", (event) => {
  if (!desktopMedia.matches && !historySheet.contains(event.target)) {
    closeDrawer();
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !desktopMedia.matches && historyDrawer.matches(":popover-open")) {
    closeDrawer();
  }
});

document.getElementById("quickScheduleBtn").addEventListener("click", () => {
  if (!desktopMedia.matches) closeDrawer();
  sendQuery("Lịch học tuần này có những môn gì?");
});

document.getElementById("sidebarBrandBtn").addEventListener("click", () => startNewConversation(true));
document.getElementById("drawerNewChatBtn").addEventListener("click", () => startNewConversation(true));
document.getElementById("clearChatBtn").addEventListener("click", () => startNewConversation(false));

document.getElementById("sidebarSearchToggleBtn").addEventListener("click", () => {
  sidebarSearchWrap.classList.toggle("hidden");
  if (!sidebarSearchWrap.classList.contains("hidden")) {
    historySearchInput.focus();
  }
});
historySearchInput.addEventListener("input", () => {
  clearTimeout(searchDebounceTimer);
  searchDebounceTimer = setTimeout(() => {
    loadConversationsList(historySearchInput.value || "");
  }, 180);
});

deepModeToggleBtn.addEventListener("click", () => {
  deepModeEnabled = !deepModeEnabled;
  deepModeToggleBtn.setAttribute("aria-pressed", String(deepModeEnabled));
  if (deepModeEnabled) {
    deepModeToggleBtn.className = "inline-flex items-center gap-1 rounded-full border border-blue-400/40 bg-blue-500/20 hover:bg-blue-500/30 px-2.5 py-1 text-[11px] font-medium text-blue-200 transition";
    deepModeToggleBtn.innerHTML = "<span>✦ Sâu (AI)</span>";
    deepModeToggleBtn.title = "Đang bật Sâu (AI): tổng hợp mạch lạc bằng Ollama. Bấm để về Nhanh (<20ms)";
  } else {
    deepModeToggleBtn.className = "inline-flex items-center gap-1 rounded-full border border-emerald-400/25 bg-emerald-500/10 hover:bg-emerald-500/20 px-2.5 py-1 text-[11px] font-medium text-emerald-300 transition";
    deepModeToggleBtn.innerHTML = "<span>⚡ Nhanh</span>";
    deepModeToggleBtn.title = "Chế độ Nhanh (<20ms). Bấm để chuyển sang chế độ Sâu (AI)";
  }
});

document.getElementById("toggleQuickChipsBtn").addEventListener("click", () => {
  quickChips.classList.toggle("hidden");
});

document.querySelectorAll(".quick-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendQuery(btn.getAttribute("data-q") || btn.textContent);
  });
});

document.querySelectorAll(".mode-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.getAttribute("data-mode");
    document.querySelectorAll(".mode-pill").forEach((p) => {
      p.className = "mode-pill rounded-full bg-transparent border border-transparent hover:bg-white/[0.06] px-4 py-1.5 text-xs font-medium text-slate-400 hover:text-slate-200 transition";
    });
    btn.className = "mode-pill rounded-full bg-white/[0.1] border border-white/[0.1] px-4 py-1.5 text-xs font-medium text-white transition";

    if (mode === "book") {
      queryInput.value = "chi tiết về chương 1 sách học máy";
      queryInput.focus();
    } else if (mode === "schedule") {
      sendQuery("Hôm nay học môn gì?");
    } else if (mode === "calendar") {
      sendQuery("Hôm nay âm lịch ngày bao nhiêu?");
    } else {
      quickChips.classList.toggle("hidden");
    }
  });
});

/* Vietnamese Voice Input via Web Speech API */
(() => {
  if (!voiceMicBtn) return;
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    voiceMicBtn.title = "Trình duyệt chưa hỗ trợ Web Speech API (SpeechRecognition)";
    voiceMicBtn.addEventListener("click", () => {
      statusText.textContent = "Trình duyệt không hỗ trợ Mic API";
      setTimeout(() => { statusText.textContent = "Sẵn sàng"; }, 2200);
    });
    return;
  }
  const recognition = new SpeechRec();
  recognition.lang = "vi-VN";
  recognition.interimResults = true;
  recognition.continuous = false;
  let listening = false;
  const setListeningUi = (on) => {
    listening = on;
    voiceMicBtn.setAttribute("aria-pressed", String(on));
    voiceMicBtn.className = on
      ? "h-8 w-8 inline-flex items-center justify-center rounded-full border border-rose-400/60 bg-rose-500/25 text-rose-200 animate-pulse transition"
      : "h-8 w-8 inline-flex items-center justify-center rounded-full border border-white/[0.08] bg-white/[0.04] hover:bg-white/[0.1] text-slate-300 hover:text-white transition";
    statusText.textContent = on ? "Đang nghe tiếng Việt..." : "Sẵn sàng";
  };
  recognition.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i++) {
      transcript += event.results[i][0].transcript;
    }
    queryInput.value = transcript.trim();
    queryInput.style.height = "auto";
    queryInput.style.height = Math.min(queryInput.scrollHeight, 144) + "px";
  };
  recognition.onerror = () => setListeningUi(false);
  recognition.onend = () => setListeningUi(false);
  voiceMicBtn.addEventListener("click", () => {
    if (listening) {
      recognition.stop();
    } else {
      try {
        setListeningUi(true);
        recognition.start();
      } catch (_) {
        setListeningUi(false);
      }
    }
  });
})();

/* Image Upload / Clipboard Ctrl+V / Drag-Drop OCR on CPU (#1 & #2) */
function revokeOcrPreviewUrl() {
  if (ocrPreviewBlobUrl) {
    URL.revokeObjectURL(ocrPreviewBlobUrl);
    ocrPreviewBlobUrl = null;
  }
}

function clearPendingOcrAttachment() {
  pendingOcrAttachment = null;
  revokeOcrPreviewUrl();
  if (ocrPreviewBar) ocrPreviewBar.classList.add("hidden");
  if (ocrExtractedDetails) ocrExtractedDetails.classList.add("hidden");
  if (ocrExtractedPreview) ocrExtractedPreview.textContent = "";
  if (ocrInsertTextBtn) ocrInsertTextBtn.classList.add("hidden");
  if (ocrImageInput) ocrImageInput.value = "";
}

async function processOcrImageFile(file) {
  if (!file) return;
  if (!API_KEY) {
    openApiKeySettingsModal("Vui lòng nhập X-API-Key trước khi dùng OCR đọc ảnh.");
    return;
  }
  const fileName = file.name || "clipboard.png";
  const selectedMode = ocrModeSelect ? ocrModeSelect.value : "vi";
  revokeOcrPreviewUrl();
  ocrPreviewBlobUrl = URL.createObjectURL(file);
  pendingOcrAttachment = {
    file,
    fileName,
    text: "",
    engine: "",
    loading: true,
  };
  if (ocrPreviewThumb) ocrPreviewThumb.src = ocrPreviewBlobUrl;
  if (ocrPreviewName) ocrPreviewName.textContent = fileName;
  if (ocrPreviewStatus) {
    ocrPreviewStatus.className = "text-[11px] text-sky-300";
    ocrPreviewStatus.textContent = "Đang chạy OCR trên CPU (0 MB VRAM)...";
  }
  if (ocrExtractedDetails) ocrExtractedDetails.classList.add("hidden");
  if (ocrInsertTextBtn) ocrInsertTextBtn.classList.add("hidden");
  if (ocrPreviewBar) ocrPreviewBar.classList.remove("hidden");

  const fd = new FormData();
  fd.append("file", file, fileName);
  try {
    const res = await fetch(`/api/v1/ocr?mode=${encodeURIComponent(selectedMode)}`, {
      method: "POST",
      headers: apiHeaders(),
      body: fd,
    });
    if (res.status === 401) {
      clearPendingOcrAttachment();
      openApiKeySettingsModal("X-API-Key không hợp lệ hoặc chưa được thiết lập.");
      return;
    }
    const d = await res.json().catch(() => ({}));
    if (!res.ok) {
      pendingOcrAttachment = null;
      if (ocrPreviewStatus) {
        ocrPreviewStatus.className = "text-[11px] text-rose-300";
        ocrPreviewStatus.textContent = d.detail || `OCR thất bại (HTTP ${res.status})`;
      }
      return;
    }
    const extracted = String(d.text || "").trim();
    pendingOcrAttachment = {
      file,
      fileName: d.file_name || fileName,
      text: extracted,
      engine: d.engine || "rapidocr",
      loading: false,
    };
    if (ocrPreviewStatus) {
      if (extracted) {
        ocrPreviewStatus.className = "text-[11px] text-emerald-300";
        ocrPreviewStatus.textContent = `Đã đọc ${d.char_count || extracted.length} ký tự (${d.engine || "cpu"} • ${d.duration_ms || 0}ms)`;
      } else {
        ocrPreviewStatus.className = "text-[11px] text-amber-300";
        ocrPreviewStatus.textContent = "Không phát hiện thấy chữ rõ ràng trong ảnh.";
      }
    }
    if (extracted) {
      if (ocrExtractedPreview) ocrExtractedPreview.textContent = extracted;
      if (ocrExtractedDetails) ocrExtractedDetails.classList.remove("hidden");
      if (ocrInsertTextBtn) ocrInsertTextBtn.classList.remove("hidden");
    }
    if (queryInput) queryInput.focus();
  } catch (err) {
    pendingOcrAttachment = null;
    if (ocrPreviewStatus) {
      ocrPreviewStatus.className = "text-[11px] text-rose-300";
      ocrPreviewStatus.textContent = `Lỗi kết nối OCR: ${err.message}`;
    }
  }
}

if (ocrImageBtn && ocrImageInput) {
  ocrImageBtn.addEventListener("click", () => ocrImageInput.click());
  ocrImageInput.addEventListener("change", () => {
    const f = ocrImageInput.files && ocrImageInput.files[0];
    if (f) processOcrImageFile(f);
  });
}
if (ocrClearBtn) {
  ocrClearBtn.addEventListener("click", clearPendingOcrAttachment);
}
if (ocrModeSelect) {
  ocrModeSelect.addEventListener("change", () => {
    if (pendingOcrAttachment && pendingOcrAttachment.file) {
      processOcrImageFile(pendingOcrAttachment.file);
    }
  });
}
if (ocrInsertTextBtn) {
  ocrInsertTextBtn.addEventListener("click", () => {
    if (!pendingOcrAttachment || !pendingOcrAttachment.text) return;
    const prefix = queryInput.value.trim();
    queryInput.value = prefix ? `${prefix}\n${pendingOcrAttachment.text}` : pendingOcrAttachment.text;
    queryInput.style.height = "auto";
    queryInput.style.height = Math.min(queryInput.scrollHeight, 144) + "px";
    clearPendingOcrAttachment();
    queryInput.focus();
  });
}

document.addEventListener("paste", (event) => {
  const items = event.clipboardData && event.clipboardData.items;
  if (!items) return;
  for (const item of items) {
    if (item.kind === "file" && String(item.type || "").startsWith("image/")) {
      const f = item.getAsFile();
      if (f) {
        event.preventDefault();
        processOcrImageFile(f);
        break;
      }
    }
  }
});

askForm.addEventListener("dragover", (event) => {
  event.preventDefault();
  askForm.classList.add("border-sky-400/70");
});
askForm.addEventListener("dragleave", () => {
  askForm.classList.remove("border-sky-400/70");
});
askForm.addEventListener("drop", (event) => {
  event.preventDefault();
  askForm.classList.remove("border-sky-400/70");
  const files = event.dataTransfer && event.dataTransfer.files;
  if (files && files[0] && String(files[0].type || "").startsWith("image/")) {
    processOcrImageFile(files[0]);
  }
});

async function sendQuery(queryText) {
  if (pendingOcrAttachment && pendingOcrAttachment.loading) {
    statusText.textContent = "Đang OCR ảnh, chờ chút...";
    return;
  }
  const rawQuery = String(queryText || "").trim();
  const ocrText = pendingOcrAttachment && pendingOcrAttachment.text ? pendingOcrAttachment.text : "";
  const ocrName = pendingOcrAttachment ? pendingOcrAttachment.fileName : "";
  const ocrEngine = pendingOcrAttachment ? pendingOcrAttachment.engine : "";
  const query = ocrText
    ? (rawQuery
      ? `${rawQuery}\n\n[Nội dung OCR từ ảnh '${ocrName}' (${ocrEngine})]:\n${ocrText}`
      : `Hãy phân tích và giải thích nội dung trích xuất từ ảnh '${ocrName}':\n\n${ocrText}`)
    : rawQuery;
  if (!query || sendBtn.disabled) return;
  if (ocrText) clearPendingOcrAttachment();

  if (!activeConversationId) {
    setActiveConversationId(generateConversationId());
  }
  const targetConvId = activeConversationId;

  const displayMsg = ocrText ? (rawQuery ? `${rawQuery}\n[Ảnh OCR: ${ocrName}]` : `[Ảnh OCR: ${ocrName}]\n${ocrText.slice(0, 180)}`) : query;
  if (inHeroMode) {
    activeConvTitle.textContent = displayMsg.length > 48 ? displayMsg.slice(0, 46) + "..." : displayMsg;
  }

  appendMessage("user", displayMsg);
  queryInput.value = "";
  queryInput.style.height = "auto";
  setBusy(true);

  let loadingNode = appendTypingBubble();
  let streamBubble = null;

  try {
    const reqBody = JSON.stringify({
      query,
      device_name: DEVICE_NAME,
      conversation_id: targetConvId,
      deep_mode: deepModeEnabled,
    });
    const res = await fetch("/api/v1/ask/stream", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: reqBody,
    });

    const contentType = res.headers.get("content-type") || "";
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      if (loadingNode) loadingNode.remove();
      appendMessage("assistant", errData.detail || `Lỗi HTTP ${res.status}`, { error: true });
    } else if (res.body && contentType.includes("text/event-stream")) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let doneData = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";
        for (const frame of frames) {
          const lines = frame.split("\n");
          for (const ln of lines) {
            if (!ln.startsWith("data:")) continue;
            const jsonStr = ln.slice(5).trim();
            if (!jsonStr) continue;
            let evt = null;
            try { evt = JSON.parse(jsonStr); } catch (_) { continue; }
            if (evt.event === "thinking" && evt.content) {
              if (loadingNode) { loadingNode.remove(); loadingNode = null; }
              if (!streamBubble) streamBubble = createStreamingAssistantBubble();
              statusText.textContent = "Đang suy nghĩ...";
              streamBubble.appendThinking(evt.content);
            } else if (evt.event === "delta" && evt.content) {
              if (loadingNode) { loadingNode.remove(); loadingNode = null; }
              if (!streamBubble) streamBubble = createStreamingAssistantBubble();
              statusText.textContent = "Đang trả lời...";
              streamBubble.appendDelta(evt.content);
            } else if (evt.event === "done") {
              doneData = evt;
              if (loadingNode) { loadingNode.remove(); loadingNode = null; }
              if (!streamBubble) streamBubble = createStreamingAssistantBubble();
              streamBubble.finalize(evt);
            }
          }
        }
      }
      if (loadingNode) { loadingNode.remove(); loadingNode = null; }
      if (doneData) {
        loadConversationsList(historySearchInput.value || "");
      } else if (!streamBubble) {
        const fb = await fetch("/api/v1/ask", {
          method: "POST",
          headers: apiHeaders({ "Content-Type": "application/json" }),
          body: reqBody,
        });
        const fbData = await fb.json();
        appendMessage("assistant", fbData.reply, { ...fbData, timestamp: new Date().toISOString() });
        loadConversationsList(historySearchInput.value || "");
      }
    } else {
      const data = await res.json();
      if (loadingNode) loadingNode.remove();
      appendMessage("assistant", data.reply, { ...data, timestamp: new Date().toISOString() });
      loadConversationsList(historySearchInput.value || "");
    }
  } catch (err) {
    if (loadingNode) loadingNode.remove();
    if (streamBubble) streamBubble.remove();
    appendMessage("assistant", `Lỗi kết nối: ${err.message}`, { error: true });
  } finally {
    setBusy(false);
    queryInput.focus();
  }
}

askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuery(queryInput.value);
});

queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = Math.min(queryInput.scrollHeight, 144) + "px";
});

// IME-safe enter-to-submit (guards standard isComposing + Safari WebKit bug 165004 keyCode === 229)
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (e.isComposing || e.keyCode === 229) {
      return;
    }
    askForm.requestSubmit();
  }
});

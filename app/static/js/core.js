/* Shared TOS Web UI State, DOM Refs, Auth Headers & Modal Helpers */
const API_KEY_STORAGE = "tos_api_key";
let API_KEY = localStorage.getItem(API_KEY_STORAGE) || "";
const DEVICE_NAME = "Web_Chat";
const CONV_STORAGE_KEY = "tos_active_conversation_id";

const mainWorkspace = document.getElementById("mainWorkspace");
const heroSection = document.getElementById("heroSection");
const heroComposerMount = document.getElementById("heroComposerMount");
const bottomComposerMount = document.getElementById("bottomComposerMount");
const chatScrollArea = document.getElementById("chatScrollArea");
const chatMessages = document.getElementById("chatMessages");
const composerUnit = document.getElementById("composerUnit");
const heroModePills = document.getElementById("heroModePills");
const quickChips = document.getElementById("quickChips");
const activeConvTitle = document.getElementById("activeConvTitle");

const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const statusText = document.getElementById("statusText");
const statusDot = document.getElementById("statusDot");
const askForm = document.getElementById("askForm");

const historyDrawer = document.getElementById("historyDrawer");
const historyScroller = historyDrawer.querySelector(".Drawer-scroller");
const historySheet = historyDrawer.querySelector(".Drawer-sheet");
const historyOpenBtn = document.getElementById("historyOpenBtn");
const historyCloseBtn = document.getElementById("historyCloseBtn");
const historyList = document.getElementById("historyList");
const historySearchInput = document.getElementById("historySearchInput");
const sidebarSearchWrap = document.getElementById("sidebarSearchWrap");
const historyCountBadge = document.getElementById("historyCountBadge");
const historyFooterCount = document.getElementById("historyFooterCount");
const sidebarBooksList = document.getElementById("sidebarBooksList");
const sidebarUserName = document.getElementById("sidebarUserName");
const userAvatarBadge = document.getElementById("userAvatarBadge");
const sidebarEngineTag = document.getElementById("sidebarEngineTag");
const deepModeToggleBtn = document.getElementById("deepModeToggleBtn");
const voiceMicBtn = document.getElementById("voiceMicBtn");

const ocrPreviewBar = document.getElementById("ocrPreviewBar");
const ocrPreviewThumb = document.getElementById("ocrPreviewThumb");
const ocrPreviewName = document.getElementById("ocrPreviewName");
const ocrPreviewStatus = document.getElementById("ocrPreviewStatus");
const ocrModeSelect = document.getElementById("ocrModeSelect");
const ocrInsertTextBtn = document.getElementById("ocrInsertTextBtn");
const ocrClearBtn = document.getElementById("ocrClearBtn");
const ocrExtractedDetails = document.getElementById("ocrExtractedDetails");
const ocrExtractedPreview = document.getElementById("ocrExtractedPreview");
const ocrImageBtn = document.getElementById("ocrImageBtn");
const ocrImageInput = document.getElementById("ocrImageInput");

const panelDialog = document.getElementById("panelDialog");
const panelDialogTitle = document.getElementById("panelDialogTitle");
const panelDialogBody = document.getElementById("panelDialogBody");
const panelDialogCloseBtn = document.getElementById("panelDialogCloseBtn");

const bookViewerDialog = document.getElementById("bookViewerDialog");
const bookViewerTitle = document.getElementById("bookViewerTitle");
const bookViewerBody = document.getElementById("bookViewerBody");
const bookViewerNewTabLink = document.getElementById("bookViewerNewTabLink");
const bookViewerAskBtn = document.getElementById("bookViewerAskBtn");
const bookViewerCloseBtn = document.getElementById("bookViewerCloseBtn");

let activeViewerBook = null;
let activeViewerBlobUrl = null;
let apiKeyPromptShown = false;
let pendingOcrAttachment = null;
let ocrPreviewBlobUrl = null;

let activeConversationId = localStorage.getItem(CONV_STORAGE_KEY) || null;
if (activeConversationId === "__new__") activeConversationId = null;

let cachedConversations = [];
let cachedBooks = [];
let pendingDeleteConvId = null;
let pendingDeleteTimer = null;
let editingConvId = null;
let isDrawerOpening = false;
let searchDebounceTimer = null;
let inHeroMode = true;
let deepModeEnabled = false;

const desktopMedia = window.matchMedia("(min-width: 1024px)");

function revokeViewerBlobUrl() {
  if (activeViewerBlobUrl) {
    URL.revokeObjectURL(activeViewerBlobUrl);
    activeViewerBlobUrl = null;
  }
}

function apiHeaders(extra = {}) {
  const base = API_KEY ? { "X-API-Key": API_KEY } : {};
  return { ...base, ...extra };
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function openPanelModal(title, html) {
  panelDialogTitle.textContent = title;
  panelDialogBody.innerHTML = html;
  panelDialog.showModal();
}

function openApiKeySettingsModal(notice = "") {
  const hintHtml = notice
    ? `<div class="rounded-xl border border-amber-400/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">${escapeHtml(notice)}</div>`
    : "";
  openPanelModal(
    "Cấu hình X-API-Key cục bộ",
    `<div class="space-y-3 text-xs">
       ${hintHtml}
       <p class="text-slate-300 leading-relaxed">Nhập giá trị <code>TOS_API_KEY</code> trong file <code>.env</code> cục bộ để xác thực API và xem tài liệu PDF an toàn (khóa được lưu trên trình duyệt hiện tại).</p>
       <div class="flex gap-2">
         <input id="apiKeySettingInput" type="password" value="${escapeHtml(API_KEY)}" placeholder="Nhập TOS_API_KEY..." class="flex-1 rounded-xl border border-white/[0.1] bg-[#0f1013] px-3 py-1.5 text-xs text-white" />
         <button type="button" onclick="saveApiKeySetting()" class="rounded-xl bg-blue-600 hover:bg-blue-500 px-3 py-1.5 text-xs font-medium text-white">Lưu</button>
       </div>
     </div>`
  );
}

/* Light-dismiss fallback for <dialog closedby="any"> */
function bindDialogLightDismiss(dlg) {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  dlg.addEventListener("click", (event) => {
    if (event.target !== dlg) return;
    const rect = dlg.getBoundingClientRect();
    const inside =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!inside) dlg.close();
  });
}

bindDialogLightDismiss(panelDialog);
bindDialogLightDismiss(bookViewerDialog);
panelDialogCloseBtn.addEventListener("click", () => panelDialog.close());
bookViewerDialog.addEventListener("close", revokeViewerBlobUrl);
bookViewerCloseBtn.addEventListener("click", () => bookViewerDialog.close());
bookViewerAskBtn.addEventListener("click", () => {
  if (!activeViewerBook) return;
  const t = activeViewerBook.title;
  bookViewerDialog.close();
  if (typeof window.askFromModal === "function") {
    window.askFromModal(t);
  }
});

window.copyText = async function (btn) {
  const text = btn.getAttribute("data-copy") || "";
  try {
    await navigator.clipboard.writeText(text);
    const old = btn.textContent;
    btn.textContent = "Đã chép";
    setTimeout(() => { btn.textContent = old; }, 1400);
  } catch (_) { }
};

window.saveApiKeySetting = function () {
  const inp = document.getElementById("apiKeySettingInput");
  if (inp && inp.value.trim()) {
    API_KEY = inp.value.trim();
    localStorage.setItem(API_KEY_STORAGE, API_KEY);
    panelDialog.close();
    if (typeof loadConversationsList === "function") loadConversationsList();
    if (typeof loadSidebarMetadata === "function") loadSidebarMetadata();
    if (typeof startNotificationStream === "function") startNotificationStream();
  }
};

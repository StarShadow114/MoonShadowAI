(() => {
  "use strict";

  const STORAGE_KEY = "moonshadow.console.v1";
  const TOKEN_KEY = "moonshadow.console.token";
  const MAX_MESSAGES = 60;
  const DEFAULT_SETTINGS = {
    temperature: 0.8,
    top_p: 1.0,
    top_k: 20,
    max_tokens: 120,
    seed: 7,
  };
  const VIEW_META = {
    chat: ["对话", "本地小模型，也可以很好用"],
    qq: ["QQ", "官方机器人控制台"],
    model: ["模型", "检查点、参数和训练信息"],
    corpus: ["语料", "可选的、明确同意的聊天语料"],
    about: ["关于", "项目信息与本机 API"],
  };
  const WELCOME_MARK = `
    <svg viewBox="0 0 48 48" aria-hidden="true">
      <defs>
        <linearGradient id="welcomeGradient" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#a78bfa"/>
          <stop offset="1" stop-color="#38bdf8"/>
        </linearGradient>
      </defs>
      <circle cx="24" cy="24" r="21" fill="none" stroke="url(#welcomeGradient)" stroke-width="1.2" opacity=".45"/>
      <path d="M30.5 11.8a14 14 0 1 0 8.2 21.9A12.2 12.2 0 0 1 30.5 11.8Z" fill="url(#welcomeGradient)"/>
      <circle cx="35" cy="14" r="1.7" fill="#e9d5ff"/>
      <circle cx="15" cy="36" r="1.1" fill="#7dd3fc"/>
    </svg>`;

  const state = {
    status: null,
    messages: [],
    settings: { ...DEFAULT_SETTINGS },
    mode: "assistant",
    token: "",
    busy: false,
    controller: null,
    refs: new Map(),
    toastTimer: null,
    corpusLoaded: false,
    qqConfigLoaded: false,
    qqDirty: false,
  };

  const el = {};

  function $(id) {
    return document.getElementById(id);
  }

  function uid() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  function safeStorageGet(key, fallback) {
    try {
      return localStorage.getItem(key) ?? fallback;
    } catch (error) {
      return fallback;
    }
  }

  function safeStorageSet(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch (error) {
      /* private mode / quota */
    }
  }

  function safeStorageRemove(key) {
    try {
      localStorage.removeItem(key);
    } catch (error) {
      /* ignore */
    }
  }

  function init() {
    el.messages = $("messages");
    el.prompt = $("prompt");
    el.sendBtn = $("sendBtn");
    el.stopBtn = $("stopBtn");
    el.charCount = $("charCount");
    el.viewTitle = $("viewTitle");
    el.viewSubtitle = $("viewSubtitle");
    el.connState = $("connState");
    el.connText = $("connText");
    el.versionLabel = $("versionLabel");
    el.backendBadge = $("backendBadge");
    el.engineBadge = $("engineBadge");
    el.inspector = $("inspector");
    el.settingsBackdrop = $("settingsBackdrop");
    el.toast = $("toast");
    el.authModal = $("authModal");
    el.authForm = $("authForm");
    el.authToken = $("authToken");
    el.authError = $("authError");
    el.modeHint = $("modeHint");
    el.inspectorEngine = $("inspectorEngine");
    el.inspectorEngineHint = $("inspectorEngineHint");

    loadSavedState();
    applySettingsToUI();
    updateModeUI();
    bindEvents();
    renderMessages();
    updateBusyUI();
    updateCharCount();

    const params = new URLSearchParams(window.location.search);
    const queryToken = params.get("token");
    if (queryToken) {
      state.token = queryToken.trim();
      safeStorageSet(TOKEN_KEY, state.token);
      params.delete("token");
      const clean = window.location.pathname + (params.toString() ? "?" + params.toString() : "");
      window.history.replaceState({}, "", clean);
    }

    const initialView = params.get("view") || (window.location.hash || "").replace(/^#/, "");
    if (VIEW_META[initialView]) switchView(initialView);

    loadStatus();
    loadCorpus();
    loadQQStatus();
    loadQQConfig();
    setInterval(() => {
      if (state.status) loadQQStatus();
    }, 15000);
  }

  // --------------------------------------------------------------------
  // Persistence
  // --------------------------------------------------------------------

  function loadSavedState() {
    state.token = safeStorageGet(TOKEN_KEY, "");
    let saved = null;
    try {
      saved = JSON.parse(safeStorageGet(STORAGE_KEY, "null"));
    } catch (error) {
      saved = null;
    }
    if (!saved || typeof saved !== "object") return;
    if (Array.isArray(saved.messages)) {
      state.messages = saved.messages
        .filter((message) => message && typeof message.content === "string")
        .slice(-MAX_MESSAGES)
        .map((message) => ({
          id: message.id || uid(),
          role: message.role === "user" ? "user" : message.role === "error" ? "error" : "assistant",
          content: message.content,
          reasoning: typeof message.reasoning === "string" ? message.reasoning : "",
          engine: message.engine || "",
          elapsed_ms: Number.isFinite(message.elapsed_ms) ? message.elapsed_ms : null,
          ts: Number.isFinite(message.ts) ? message.ts : Date.now(),
        }));
    }
    if (saved.settings && typeof saved.settings === "object") {
      state.settings = sanitizeSettings(saved.settings);
    }
    if (saved.mode === "story" || saved.mode === "assistant") {
      state.mode = saved.mode;
    }
  }

  function sanitizeSettings(input) {
    const result = { ...DEFAULT_SETTINGS };
    const number = (value, fallback) => {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : fallback;
    };
    result.temperature = clamp(number(input.temperature, 0.8), 0, 1.6);
    result.top_p = clamp(number(input.top_p, 1), 0.1, 1);
    result.top_k = Math.round(clamp(number(input.top_k, 20), 0, 100));
    result.max_tokens = Math.round(clamp(number(input.max_tokens, 120), 16, 512));
    result.seed = Math.round(clamp(number(input.seed, 7), 0, 2147483647));
    return result;
  }

  function saveState() {
    const messages = state.messages.slice(-MAX_MESSAGES).map((message) => ({
      id: message.id,
      role: message.role,
      content: message.content,
      reasoning: message.reasoning || "",
      engine: message.engine || "",
      elapsed_ms: message.elapsed_ms ?? null,
      ts: message.ts || Date.now(),
    }));
    safeStorageSet(STORAGE_KEY, JSON.stringify({
      messages,
      settings: state.settings,
      mode: state.mode,
    }));
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  // --------------------------------------------------------------------
  // DOM helpers
  // --------------------------------------------------------------------

  function bindEvents() {
    document.querySelectorAll(".nav-item[data-view]").forEach((button) => {
      button.addEventListener("click", () => switchView(button.dataset.view));
    });
    document.querySelectorAll("[data-view-link]").forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        switchView(link.dataset.viewLink);
      });
    });

    $("newChat").addEventListener("click", newChat);
    el.sendBtn.addEventListener("click", () => sendMessage());
    el.stopBtn.addEventListener("click", stopGeneration);

    el.prompt.addEventListener("input", () => {
      autoGrow();
      updateCharCount();
    });
    el.prompt.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || event.shiftKey) return;
      if (event.isComposing || event.keyCode === 229) return;
      event.preventDefault();
      sendMessage();
    });

    document.querySelectorAll("[data-mode]").forEach((button) => {
      button.addEventListener("click", () => {
        state.mode = button.dataset.mode === "story" ? "story" : "assistant";
        updateModeUI();
        saveState();
      });
    });

    document.querySelectorAll(".chips").forEach((container) => {
      container.addEventListener("click", (event) => {
        const button = event.target.closest("[data-prompt]");
        if (!button) return;
        el.prompt.value = button.dataset.prompt;
        autoGrow();
        updateCharCount();
        el.prompt.focus();
      });
    });

    bindSettings();
    bindInspector();
    bindAuth();
    bindCopyActions();

    $("refreshCorpus").addEventListener("click", loadCorpus);
    $("qqRefresh").addEventListener("click", () => {
      loadQQStatus();
      loadQQConfig(true);
    });
    $("qqSave").addEventListener("click", () => saveQQConfig());
    $("qqDisable").addEventListener("click", () => saveQQConfig(false));
    document.querySelectorAll("#view-qq input, #view-qq select").forEach((field) => {
      field.addEventListener("input", () => { state.qqDirty = true; });
      field.addEventListener("change", () => { state.qqDirty = true; });
    });
    $("resetSettings").addEventListener("click", () => {
      state.settings = { ...DEFAULT_SETTINGS };
      applySettingsToUI();
      saveState();
      showToast("已恢复默认参数");
    });

    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (!el.authModal.hidden) return;
      closeInspector();
    });
  }

  function bindSettings() {
    const fields = [
      ["temperature", "temperature", "temperatureValue", (value) => Number(value).toFixed(2)],
      ["topP", "top_p", "topPValue", (value) => Number(value).toFixed(2)],
      ["topK", "top_k", "topKValue", (value) => String(Math.round(Number(value)))],
      ["maxTokens", "max_tokens", "maxTokensValue", (value) => String(Math.round(Number(value)))],
    ];
    fields.forEach(([id, key, outputId, format]) => {
      const input = $(id);
      input.addEventListener("input", () => {
        state.settings[key] = Number(input.value);
        $(outputId).textContent = format(input.value);
        saveState();
      });
    });
    const seed = $("seed");
    seed.addEventListener("change", () => {
      state.settings.seed = Math.round(clamp(Number(seed.value) || 0, 0, 2147483647));
      seed.value = state.settings.seed;
      saveState();
    });
  }

  function applySettingsToUI() {
    $("temperature").value = state.settings.temperature;
    $("temperatureValue").textContent = state.settings.temperature.toFixed(2);
    $("topP").value = state.settings.top_p;
    $("topPValue").textContent = state.settings.top_p.toFixed(2);
    $("topK").value = state.settings.top_k;
    $("topKValue").textContent = String(state.settings.top_k);
    $("maxTokens").value = state.settings.max_tokens;
    $("maxTokensValue").textContent = String(state.settings.max_tokens);
    $("seed").value = state.settings.seed;
  }

  function bindInspector() {
    $("settingsToggle").addEventListener("click", () => {
      el.inspector.classList.add("open");
      el.settingsBackdrop.hidden = false;
    });
    $("closeSettings").addEventListener("click", closeInspector);
    el.settingsBackdrop.addEventListener("click", closeInspector);
  }

  function closeInspector() {
    el.inspector.classList.remove("open");
    el.settingsBackdrop.hidden = true;
  }

  function bindAuth() {
    el.authForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const token = el.authToken.value.trim();
      if (!token) {
        el.authError.textContent = "请输入 token。";
        return;
      }
      state.token = token;
      safeStorageSet(TOKEN_KEY, token);
      el.authError.textContent = "";
      try {
        await loadStatus(true);
        if (state.status) {
          el.authModal.hidden = true;
          loadCorpus();
          showToast("已连接控制台");
        } else {
          el.authError.textContent = "token 无效，请重试。";
        }
      } catch (error) {
        el.authError.textContent = "token 无效，请重试。";
      }
    });
  }

  function bindCopyActions() {
    document.addEventListener("click", (event) => {
      const button = event.target.closest(".copy-btn");
      if (!button) return;
      copyText(button.dataset.copy || "");
    });
  }

  // --------------------------------------------------------------------
  // API
  // --------------------------------------------------------------------

  async function apiFetch(path, options) {
    const headers = new Headers(options && options.headers ? options.headers : {});
    if (state.token) headers.set("Authorization", "Bearer " + state.token);
    const response = await fetch(path, { ...(options || {}), headers });
    if (response.status === 401) {
      showAuth("需要访问 token。");
      const error = new Error("unauthorized");
      error.status = 401;
      throw error;
    }
    if (!response.ok) {
      let message = response.statusText || ("HTTP " + response.status);
      try {
        const data = await response.json();
        if (data && data.error) message = data.error;
      } catch (error) {
        /* not JSON */
      }
      throw new Error(message);
    }
    return response;
  }

  async function apiJSON(path, options) {
    const response = await apiFetch(path, options);
    return response.json();
  }

  function showAuth(message) {
    el.authModal.hidden = false;
    el.authError.textContent = message || "";
    setTimeout(() => el.authToken.focus(), 30);
  }

  async function loadStatus(quiet) {
    try {
      const data = await apiJSON("/api/status");
      state.status = data;
      setConnection("online", "已连接");
      updateStatusUI(data);
      return data;
    } catch (error) {
      if (error.status === 401) return null;
      setConnection("offline", "控制台离线");
      if (!quiet) showToast("无法连接控制台：" + error.message);
      return null;
    }
  }

  async function loadCorpus() {
    try {
      const data = await apiJSON("/api/corpus");
      renderCorpus(data);
      state.corpusLoaded = true;
    } catch (error) {
      if (error.status === 401) return;
      setConnection("offline", "控制台离线");
    }
  }

  // --------------------------------------------------------------------
  // Status panel
  // --------------------------------------------------------------------

  function setConnection(kind, text) {
    el.connState.dataset.state = kind;
    el.connText.textContent = text;
  }

  function updateStatusUI(data) {
    el.versionLabel.textContent = "v" + (data.version || "2.1.0");
    el.backendBadge.textContent = data.backend || "—";
    el.backendBadge.title = "计算后端：" + (data.backend || "—");
    const engine = data.engine || {};
    const shortEngine = shortenEngine(engine.description || engine.name || "—");
    el.engineBadge.textContent = shortEngine;
    el.engineBadge.title = engine.description || "";
    el.inspectorEngine.textContent = shortEngine;
    el.inspectorEngineHint.textContent = engine.remote
      ? "通过 OpenAI 兼容接口回答开放问题。"
      : "只处理时间、计算、文本变换等有限指令，不会假装是大模型。";
    el.modeHint.textContent = state.mode === "story"
      ? "GRU 字符续写，不执行指令"
      : (engine.remote ? "外部模型指令模式" : "有限本地指令 / 外部模型");
    el.modeHint.title = el.modeHint.textContent;

    renderModel(data);
    renderAbout(data);
  }

  function shortenEngine(text) {
    const value = String(text || "—");
    if (value.indexOf("本地指令") >= 0) return "本地指令层";
    if (value.indexOf("OpenAI") >= 0) {
      const model = value.split("·").pop().trim();
      return model ? "外部 · " + model : "外部模型";
    }
    return value.length > 20 ? value.slice(0, 19) + "…" : value;
  }

  async function loadQQStatus() {
    try {
      const data = await apiJSON("/api/qq/status");
      renderQQ(data);
    } catch (error) {
      if (error.status === 401) return;
      const stateText = $("qqState");
      if (stateText) stateText.textContent = "离线";
    }
  }

  async function loadQQConfig(force) {
    try {
      const data = await apiJSON("/api/qq/config");
      state.qqConfig = data;
      state.qqConfigLoaded = true;
      if (force || !state.qqDirty) renderQQConfig(data);
    } catch (error) {
      if (error.status === 401) return;
    }
  }

  function renderQQConfig(data) {
    const config = data || {};
    $("qqAppIdInput").value = config.app_id || "";
    $("qqAppSecretInput").value = "";
    $("qqAppSecretInput").placeholder = config.app_secret_set
      ? "已保存，留空不修改"
      : "QQ 开放平台 AppSecret";
    $("qqSandbox").checked = Boolean(config.sandbox);
    $("qqEnabled").checked = Boolean(config.enabled);
    if ($("qqThinkMode")) $("qqThinkMode").value = config.think_mode || "hide";
    state.qqDirty = false;
  }

  function setQQFormStatus(text, isError) {
    const node = $("qqFormStatus");
    node.textContent = text || "";
    node.classList.toggle("is-error", Boolean(isError));
  }

  function renderQQ(data) {
    const enabled = Boolean(data.enabled);
    const running = Boolean(data.running);
    const connected = Boolean(data.connected);
    const installed = Boolean(data.dependencies_installed);
    $("qqState").textContent = !enabled
      ? "未启用"
      : connected ? "已连接" : running ? "连接中" : "待连接";
    $("qqStateHint").textContent = !installed
      ? "缺少 qq-botpy"
      : connected ? "QQ 官方机器人在线" : "保存后通过 WebSocket 连接";
    $("qqEvents").textContent = formatNumber(data.events);
    $("qqReplies").textContent = formatNumber(data.replies);
    $("qqSelfId").textContent = data.app_id || "—";
    $("qqDependency").textContent = installed ? "qq-botpy 已安装" : "qq-botpy 未安装";
    $("qqLastEvent").textContent = data.last_event_at
      ? (data.last_event_type || "message") + " · " + formatDate(data.last_event_at)
      : "—";
    $("qqLastError").textContent = data.last_error || "无";
    $("qqLastError").title = data.last_error || "";
    const sandboxWarning = $("qqSandboxWarning");
    if (sandboxWarning) sandboxWarning.hidden = !(Boolean(data.sandbox) && connected && Number(data.events) === 0);
  }

  async function saveQQConfig(enabledOverride) {
    const enabled = enabledOverride === undefined
      ? $("qqEnabled").checked
      : Boolean(enabledOverride);
    const appId = $("qqAppIdInput").value.trim();
    const secret = $("qqAppSecretInput").value;
    const hasSavedSecret = Boolean(state.qqConfig && state.qqConfig.app_secret_set);
    if (enabled && (!appId || (!secret && !hasSavedSecret))) {
      setQQFormStatus("启用 QQ 机器人前需要填写 AppID 和 AppSecret。", true);
      return;
    }
    const payload = {
      enabled,
      app_id: appId,
      app_secret: secret,
      sandbox: $("qqSandbox").checked,
      think_mode: $("qqThinkMode") ? $("qqThinkMode").value : "hide",
    };
    $("qqSave").disabled = true;
    setQQFormStatus(enabled ? "正在保存并连接…" : "正在停止…");
    try {
      const result = await apiJSON("/api/qq/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.qqConfig = result.config || {};
      state.qqDirty = false;
      renderQQConfig(result.config || {});
      const status = result.status || {};
      renderQQ(status);
      if (enabled && status.dependencies_installed === false) {
        setQQFormStatus("已保存，但未安装 qq-botpy：python3 -m pip install qq-botpy", true);
      } else {
        setQQFormStatus(enabled ? "已保存，QQ 官方机器人已启动。" : "已停止 QQ 机器人。");
      }
      showToast(enabled ? "QQ 机器人已保存" : "QQ 机器人已停止");
      loadQQStatus();
    } catch (error) {
      if (error.status !== 401) setQQFormStatus("保存失败：" + error.message, true);
    } finally {
      $("qqSave").disabled = false;
    }
  }

  function renderModel(data) {
    const model = data.model || {};
    const checkpoint = data.checkpoint || {};
    const training = data.training || {};

    $("statParams").textContent = formatNumber(model.parameters);
    $("statVocab").textContent = formatNumber(model.vocab_size);
    $("statBackend").textContent = data.backend || "—";
    $("statBackendHint").textContent = data.backend === "numpy" ? "NumPy 加速" : "纯 Python 后端";
    $("statSize").textContent = checkpoint.size_bytes ? formatBytes(checkpoint.size_bytes) : "—";
    $("statPath").textContent = basename(checkpoint.path || "—");
    $("statPath").title = checkpoint.path || "";

    const modelRows = [
      ["架构", model.architecture || "—"],
      ["参数量", formatNumber(model.parameters)],
      ["词表", formatNumber(model.vocab_size) + " 字符"],
      ["嵌入维度", model.emb_dim != null ? String(model.emb_dim) : "—"],
      ["隐藏维度", model.hidden_dim != null ? String(model.hidden_dim) : "—"],
      ["Dropout", model.dropout != null ? Number(model.dropout).toFixed(2) : "—"],
      ["计算后端", data.backend || "—"],
      ["检查点", basename(checkpoint.path || "—")],
    ];
    fillDetailList($("modelDetails"), modelRows);

    const trainingRows = [];
    if (training && Object.keys(training).length) {
      if (training.steps != null) trainingRows.push(["训练步数", formatNumber(training.steps)]);
      if (training.best_val_loss != null) trainingRows.push(["最佳验证损失", Number(training.best_val_loss).toFixed(4)]);
      if (training.seq_len != null) trainingRows.push(["序列长度", String(training.seq_len)]);
      if (training.batch_size != null) trainingRows.push(["批大小", String(training.batch_size)]);
      if (training.elapsed_seconds != null) trainingRows.push(["训练耗时", formatDuration(training.elapsed_seconds)]);
      if (training.created_at) trainingRows.push(["创建时间", String(training.created_at)]);
      if (training.resumed_from) trainingRows.push(["续训自", String(training.resumed_from)]);
    }
    if (!trainingRows.length) {
      trainingRows.push(["训练元数据", "未记录（演示检查点）"]);
      trainingRows.push(["加载耗时", training.load_seconds != null ? formatDuration(training.load_seconds) : "—"]);
    }
    fillDetailList($("trainingDetails"), trainingRows);
  }

  function renderAbout(data) {
    $("aboutVersion").textContent = "v" + (data.version || "—");
    $("aboutEngine").textContent = (data.engine && data.engine.name) || "—";
    $("capabilities").textContent = data.capabilities || "暂无能力说明。";
  }

  function fillDetailList(container, rows) {
    container.innerHTML = "";
    rows.forEach(([key, value]) => {
      const row = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = key;
      dd.textContent = value;
      row.appendChild(dt);
      row.appendChild(dd);
      container.appendChild(row);
    });
  }

  // --------------------------------------------------------------------
  // Corpus panel
  // --------------------------------------------------------------------

  function renderCorpus(data) {
    $("corpusMessages").textContent = formatNumber(data.messages);
    $("corpusChars").textContent = formatNumber(data.chars);
    const sources = Object.entries(data.sources || {}).sort((a, b) => b[1] - a[1]);
    $("corpusSourcesCount").textContent = String(sources.length);
    $("corpusLast").textContent = data.last_ts ? formatDate(data.last_ts) : "—";
    $("corpusPath").textContent = data.path || "—";
    $("corpusPath").title = data.path || "";

    const list = $("sourcesList");
    list.innerHTML = "";
    const empty = $("corpusEmpty");
    if (!sources.length) {
      empty.hidden = false;
      return;
    }
    empty.hidden = true;
    const max = Math.max(...sources.map(([, count]) => count), 1);
    sources.forEach(([name, count]) => {
      const row = document.createElement("div");
      row.className = "source-row";
      const label = document.createElement("span");
      label.textContent = name;
      const track = document.createElement("div");
      track.className = "source-track";
      const fill = document.createElement("div");
      fill.className = "source-fill";
      fill.style.width = Math.max(4, Math.round((count / max) * 100)) + "%";
      track.appendChild(fill);
      const value = document.createElement("b");
      value.textContent = formatNumber(count);
      row.appendChild(label);
      row.appendChild(track);
      row.appendChild(value);
      list.appendChild(row);
    });
  }

  // --------------------------------------------------------------------
  // Navigation
  // --------------------------------------------------------------------

  function switchView(view) {
    if (!VIEW_META[view]) view = "chat";
    document.querySelectorAll(".nav-item[data-view]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.view === view);
    });
    document.querySelectorAll(".view").forEach((section) => {
      section.classList.toggle("is-active", section.id === "view-" + view);
    });
    el.viewTitle.textContent = VIEW_META[view][0];
    el.viewSubtitle.textContent = VIEW_META[view][1];
    closeInspector();
    if (view === "corpus") loadCorpus();
    if (view === "qq") {
      loadQQStatus();
      loadQQConfig();
    }
    if (view === "chat") scrollBottom(true);
  }

  // --------------------------------------------------------------------
  // Chat rendering
  // --------------------------------------------------------------------

  function renderMessages() {
    el.messages.innerHTML = "";
    state.refs.clear();
    if (!state.messages.length) {
      renderWelcome();
      return;
    }
    state.messages.forEach((message) => appendMessageElement(message, false));
    scrollBottom(true);
  }

  function renderWelcome() {
    const wrapper = document.createElement("div");
    wrapper.className = "welcome";
    const mark = document.createElement("div");
    mark.className = "welcome-mark";
    mark.innerHTML = WELCOME_MARK;
    const title = document.createElement("h2");
    title.textContent = "今晚，月光在听";
    const copy = document.createElement("p");
    copy.textContent = "这是项目自带的轻量控制台。可以下指令、做文本变换，也可以切到续写模式，让 57 万参数的小 GRU 接着写。";
    const chips = document.createElement("div");
    chips.className = "welcome-chips";
    [
      ["能做什么", "/help"],
      ["续写一段", "夜里，月光"],
      ["算 3*(4+2)", "计算 3*(4+2)"],
      ["现在几点", "现在几点"],
    ].forEach(([label, prompt]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.dataset.prompt = prompt;
      button.addEventListener("click", () => sendMessage(prompt));
      chips.appendChild(button);
    });
    wrapper.appendChild(mark);
    wrapper.appendChild(title);
    wrapper.appendChild(copy);
    wrapper.appendChild(chips);
    el.messages.appendChild(wrapper);
  }

  function appendMessageElement(message, animate) {
    const wrap = document.createElement("article");
    wrap.className = "message " + (message.role || "assistant");
    wrap.dataset.id = message.id;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = message.role === "user" ? "你" : message.role === "error" ? "!" : "月";

    const body = document.createElement("div");
    body.className = "msg-body";
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    body.appendChild(meta);
    body.appendChild(bubble);
    wrap.appendChild(avatar);
    wrap.appendChild(body);
    if (animate) wrap.style.animationDelay = "0ms";

    el.messages.appendChild(wrap);
    const ref = { wrap, meta, bubble };
    state.refs.set(message.id, ref);
    refreshMeta(message, ref);
    paintBubble(message, ref, false);
    if (message.role === "assistant" && message.content) addCopyAction(message, ref);
    return ref;
  }

  function refreshMeta(message, ref) {
    const target = ref || state.refs.get(message.id);
    if (!target || !target.meta) return;
    const parts = [message.role === "user" ? "你" : message.role === "error" ? "错误" : "月光"];
    if (message.role === "assistant" && message.engine) parts.push(shortenEngine(message.engine));
    if (message.role === "assistant" && Number.isFinite(message.elapsed_ms)) {
      parts.push(message.elapsed_ms + " ms");
    }
    if (message.ts) parts.push(formatTime(message.ts));
    target.meta.textContent = parts.join(" · ");
  }

  function paintBubble(message, ref, cursor) {
    const target = ref || state.refs.get(message.id);
    if (!target) return;
    const isTyping = message.role === "assistant" && !message.content && !message.reasoning && !message.elapsed_ms;
    target.bubble.textContent = "";
    if (message.reasoning) {
      const details = document.createElement("details");
      details.className = "think-block";
      const summary = document.createElement("summary");
      summary.textContent = "思考过程";
      const body = document.createElement("div");
      body.className = "think-body";
      body.textContent = message.reasoning;
      details.appendChild(summary);
      details.appendChild(body);
      target.bubble.appendChild(details);
    }
    if (message.content) {
      const answer = document.createElement("div");
      answer.className = "answer-body";
      answer.textContent = message.content;
      target.bubble.appendChild(answer);
    }
    if (isTyping) {
      const typing = document.createElement("span");
      typing.className = "typing";
      typing.innerHTML = "<i></i><i></i><i></i>";
      const label = document.createElement("span");
      label.className = "typing-label";
      label.textContent = "正在生成";
      typing.appendChild(label);
      target.bubble.appendChild(typing);
    } else if (cursor) {
      const mark = document.createElement("span");
      mark.className = "cursor";
      target.bubble.appendChild(mark);
    }
  }

  function addCopyAction(message, ref) {
    if (!ref || message.role !== "assistant" || !message.content) return;
    if (ref.actions) return;
    const actions = document.createElement("div");
    actions.className = "msg-actions";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "msg-action";
    button.textContent = "复制";
    button.addEventListener("click", () => copyText(message.content));
    actions.appendChild(button);
    if (ref.bubble && ref.bubble.parentNode) {
      ref.bubble.parentNode.appendChild(actions);
    } else {
      ref.wrap.appendChild(actions);
    }
    ref.actions = actions;
  }

  function addMessage(role, content, extra) {
    const message = {
      id: uid(),
      role,
      content,
      ts: Date.now(),
      engine: "",
      elapsed_ms: null,
      ...(extra || {}),
    };
    state.messages.push(message);
    if (state.messages.length > MAX_MESSAGES) {
      const removed = state.messages.shift();
      state.refs.delete(removed.id);
      const node = el.messages.querySelector('[data-id="' + removed.id + '"]');
      if (node) node.remove();
    }
    return message;
  }

  function scrollBottom(force) {
    if (!el.messages) return;
    const distance = el.messages.scrollHeight - el.messages.scrollTop - el.messages.clientHeight;
    if (force || distance < 180) {
      el.messages.scrollTop = el.messages.scrollHeight;
    }
  }

  // --------------------------------------------------------------------
  // Chat request
  // --------------------------------------------------------------------

  async function sendMessage(forcedText) {
    if (state.busy) return;
    const text = (forcedText != null ? forcedText : el.prompt.value).trim();
    if (!text) {
      el.prompt.focus();
      return;
    }
    if (text.length > 4000) {
      showToast("消息最多 4000 字");
      return;
    }

    if (!state.messages.length) {
      el.messages.innerHTML = "";
    }
    const userMessage = addMessage("user", text);
    appendMessageElement(userMessage, true);
    el.prompt.value = "";
    autoGrow();
    updateCharCount();

    const assistant = addMessage("assistant", "");
    const assistantRef = appendMessageElement(assistant, true);
    state.busy = true;
    state.controller = new AbortController();
    updateBusyUI();
    saveState();
    scrollBottom(true);

    const started = performance.now();
    let streamStarted = false;
    try {
      const response = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          mode: state.mode,
          stream: true,
          ...state.settings,
        }),
        signal: state.controller.signal,
      });

      const contentType = response.headers.get("Content-Type") || "";
      if (contentType.indexOf("application/json") >= 0) {
        const data = await response.json();
        assistant.content = String(data.reply || "");
        assistant.reasoning = String(data.reasoning || "");
        assistant.engine = data.engine || "";
        assistant.elapsed_ms = Number.isFinite(data.elapsed_ms) ? data.elapsed_ms : Math.round(performance.now() - started);
        finishAssistant(assistant, assistantRef);
        return;
      }
      if (!response.body) {
        throw new Error("浏览器不支持流式响应");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const result = await reader.read();
        if (result.done) break;
        buffer += decoder.decode(result.value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (line) {
            streamStarted = handleStreamEvent(line, assistant, assistantRef, started) || streamStarted;
          }
        }
      }
      if (buffer.trim()) {
        streamStarted = handleStreamEvent(buffer.trim(), assistant, assistantRef, started) || streamStarted;
      }
      if (!assistant.content && assistant.role === "assistant") {
        assistant.content = "（没有返回内容）";
      }
      finishAssistant(assistant, assistantRef);
    } catch (error) {
      if (error.name === "AbortError") {
        assistant.content = assistant.content
          ? assistant.content + "\n\n[已停止]"
          : "[已停止]";
      } else if (error.status === 401) {
        assistant.role = "error";
        assistant.content = "需要访问 token，已弹出登录框。";
      } else {
        assistant.role = "error";
        assistant.content = "请求失败：" + error.message;
      }
      paintBubble(assistant, assistantRef, false);
      refreshMeta(assistant, assistantRef);
      addCopyAction(assistant, assistantRef);
    } finally {
      state.busy = false;
      state.controller = null;
      updateBusyUI();
      saveState();
      scrollBottom(true);
    }
  }

  function handleStreamEvent(line, assistant, ref, started) {
    let event;
    try {
      event = JSON.parse(line);
    } catch (error) {
      return false;
    }
    if (event.type === "start") {
      assistant.engine = event.engine || "";
      refreshMeta(assistant, ref);
      return true;
    }
    if (event.type === "reasoning") {
      assistant.reasoning += String(event.text || "");
      paintBubble(assistant, ref, true);
      refreshMeta(assistant, ref);
      scrollBottom(false);
      return true;
    }
    if (event.type === "delta") {
      assistant.content += String(event.text || "");
      paintBubble(assistant, ref, true);
      refreshMeta(assistant, ref);
      scrollBottom(false);
      return true;
    }
    if (event.type === "done") {
      assistant.engine = event.engine || assistant.engine;
      assistant.elapsed_ms = Number.isFinite(event.elapsed_ms)
        ? event.elapsed_ms
        : Math.round(performance.now() - started);
      refreshMeta(assistant, ref);
      return true;
    }
    if (event.type === "error") {
      assistant.role = "error";
      assistant.content = "出错了：" + (event.error || "未知错误");
      paintBubble(assistant, ref, false);
      refreshMeta(assistant, ref);
      return true;
    }
    return false;
  }

  function finishAssistant(message, ref) {
    if (message.role === "assistant" && !message.elapsed_ms) {
      message.elapsed_ms = 0;
    }
    if (message.role === "error" && !message.elapsed_ms) {
      message.elapsed_ms = null;
    }
    paintBubble(message, ref, false);
    refreshMeta(message, ref);
    addCopyAction(message, ref);
    saveState();
  }

  function stopGeneration() {
    if (state.controller) {
      state.controller.abort();
    }
  }

  function updateBusyUI() {
    el.sendBtn.hidden = state.busy;
    el.stopBtn.hidden = !state.busy;
    el.sendBtn.disabled = state.busy;
    el.prompt.setAttribute("aria-busy", state.busy ? "true" : "false");
  }

  function newChat() {
    if (state.busy) stopGeneration();
    state.messages = [];
    state.refs.clear();
    renderMessages();
    saveState();
    el.prompt.focus();
    showToast("已开始新对话");
  }

  // --------------------------------------------------------------------
  // Composer
  // --------------------------------------------------------------------

  function autoGrow() {
    el.prompt.style.height = "auto";
    el.prompt.style.height = Math.min(el.prompt.scrollHeight, 160) + "px";
  }

  function updateCharCount() {
    el.charCount.textContent = el.prompt.value.length + " / 4000";
  }

  function updateModeUI() {
    document.querySelectorAll("[data-mode]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.mode === state.mode);
    });
    if (state.status) {
      const engine = state.status.engine || {};
      el.modeHint.textContent = state.mode === "story"
        ? "GRU 字符续写，不执行指令"
        : (engine.remote ? "外部模型指令模式" : "有限本地指令 / 外部模型");
    }
  }

  // --------------------------------------------------------------------
  // Utilities
  // --------------------------------------------------------------------

  function formatNumber(value) {
    if (value == null || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    try {
      return new Intl.NumberFormat("zh-CN").format(number);
    } catch (error) {
      return String(number);
    }
  }

  function formatBytes(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return "—";
    if (value < 1024) return value + " B";
    if (value < 1024 * 1024) return (value / 1024).toFixed(1) + " KB";
    return (value / 1024 / 1024).toFixed(1) + " MB";
  }

  function formatDuration(seconds) {
    const value = Number(seconds);
    if (!Number.isFinite(value)) return "—";
    if (value < 60) return value.toFixed(value < 10 ? 1 : 0) + " 秒";
    if (value < 3600) return (value / 60).toFixed(1) + " 分钟";
    return (value / 3600).toFixed(1) + " 小时";
  }

  function formatTime(timestamp) {
    try {
      return new Date(timestamp).toLocaleTimeString("zh-CN", {
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch (error) {
      return "";
    }
  }

  function formatDate(timestamp) {
    try {
      return new Date(timestamp).toLocaleString("zh-CN", {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch (error) {
      return String(timestamp);
    }
  }

  function basename(path) {
    const value = String(path || "");
    const parts = value.split(/[\\/]/);
    return parts[parts.length - 1] || value;
  }

  function showToast(message) {
    el.toast.textContent = message;
    el.toast.classList.add("show");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => el.toast.classList.remove("show"), 2200);
  }

  async function copyText(text) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      showToast("已复制");
      return;
    } catch (error) {
      /* fall through */
    }
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      showToast("已复制");
    } catch (error) {
      showToast("复制失败");
    } finally {
      area.remove();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = { pendingEmail: "", devCode: "" };

  function toast(message) {
    const node = $("toast");
    node.textContent = message;
    node.classList.add("is-visible");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => node.classList.remove("is-visible"), 2600);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      credentials: "same-origin",
      headers: options.body ? { "Content-Type": "application/json" } : {},
      ...options,
    });
    let data = null;
    try {
      data = await response.json();
    } catch (error) {
      data = null;
    }
    if (!response.ok) {
      const message = (data && (data.error || data.message)) || "请求失败（HTTP " + response.status + "）";
      const error = new Error(typeof message === "string" ? message : JSON.stringify(message));
      error.status = response.status;
      error.code = data && data.code;
      throw error;
    }
    return data || {};
  }

  function setMessage(id, message, isError = false) {
    const node = $(id);
    node.textContent = message || "";
    node.classList.toggle("error", Boolean(isError));
  }

  function showDashboard(user) {
    $("authView").hidden = true;
    $("dashboard").hidden = false;
    $("logoutBtn").hidden = false;
    $("dashUsername").textContent = user.username || "开发者";
    $("dashEmail").textContent = user.email || "";
    loadOverview();
    loadKeys();
    loadUsage();
  }

  function showAuth() {
    $("authView").hidden = false;
    $("dashboard").hidden = true;
    $("logoutBtn").hidden = true;
    switchAuth("login");
  }

  function switchAuth(tab) {
    document.querySelectorAll("[data-auth-tab]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.authTab === tab);
    });
    $("loginForm").hidden = tab !== "login";
    $("registerForm").hidden = tab !== "register";
    $("verifyForm").hidden = true;
  }

  async function loadMe() {
    try {
      const data = await api("/api/auth/me");
      showDashboard(data.user);
    } catch (error) {
      if (error.status === 401) {
        showAuth();
        return;
      }
      showAuth();
      toast(error.message);
    }
  }

  async function loadOverview() {
    try {
      const data = await api("/api/platform/overview");
      $("statBalance").textContent = "¥" + data.balance.yuan;
      $("statBalanceTokens").textContent = data.balance.tokens.toLocaleString() + " tokens";
      $("statSpent").textContent = "¥" + data.spent.yuan;
      $("statCalls").textContent = data.spent.calls + " 次调用";
      $("statMonth").textContent = "¥" + data.month.yuan;
      $("statMonthCalls").textContent = data.month.calls + " 次 / 近 30 天";
      $("statKeys").textContent = String(data.keys);
      $("dashUsername").textContent = data.user.username;
      $("dashEmail").textContent = data.user.email;
    } catch (error) {
      if (error.status === 401) showAuth();
      else toast(error.message);
    }
  }

  async function loadKeys() {
    const list = $("keysList");
    try {
      const data = await api("/api/platform/keys");
      list.textContent = "";
      if (!data.keys || !data.keys.length) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "还没有密钥。生成一个后就能调用 /v1/chat/completions。";
        list.appendChild(empty);
        return;
      }
      data.keys.forEach((key) => {
        const row = document.createElement("div");
        row.className = "key-row";
        const meta = document.createElement("div");
        meta.className = "key-meta";
        const title = document.createElement("strong");
        title.textContent = key.name || "未命名密钥";
        const detail = document.createElement("small");
        detail.textContent = key.prefix + "… · 创建于 " + new Date(key.created_at * 1000).toLocaleDateString();
        meta.append(title, detail);
        const remove = document.createElement("button");
        remove.type = "button";
        remove.textContent = "撤销";
        remove.addEventListener("click", async () => {
          if (!window.confirm("撤销后使用该密钥的请求会立即失效，确定吗？")) return;
          try {
            await api("/api/platform/keys/" + encodeURIComponent(key.id), { method: "DELETE" });
            toast("密钥已撤销");
            loadKeys();
            loadOverview();
          } catch (error) {
            toast(error.message);
          }
        });
        row.append(meta, remove);
        list.appendChild(row);
      });
    } catch (error) {
      list.textContent = error.message;
    }
  }

  async function loadUsage() {
    const body = $("usageBody");
    try {
      const data = await api("/api/platform/usage?limit=30");
      body.textContent = "";
      if (!data.usage || !data.usage.length) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 6;
        cell.className = "muted";
        cell.textContent = "还没有 API 调用记录。";
        row.appendChild(cell);
        body.appendChild(row);
        return;
      }
      data.usage.forEach((item) => {
        const row = document.createElement("tr");
        const values = [
          new Date(item.created_at * 1000).toLocaleString(),
          item.model,
          String(item.prompt_tokens),
          String(item.completion_tokens),
          "¥" + item.cost_yuan,
          item.status === "ok" ? "成功" : item.status,
        ];
        values.forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = value;
          row.appendChild(cell);
        });
        body.appendChild(row);
      });
    } catch (error) {
      if (error.status === 401) showAuth();
      else body.textContent = error.message;
    }
  }

  function bind() {
    document.querySelectorAll("[data-auth-tab]").forEach((button) => {
      button.addEventListener("click", () => switchAuth(button.dataset.authTab));
    });

    $("loginForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      setMessage("loginError", "");
      const button = event.submitter;
      if (button) button.disabled = true;
      try {
        const data = await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            identifier: $("loginIdentifier").value.trim(),
            password: $("loginPassword").value,
          }),
        });
        toast("登录成功");
        showDashboard(data.user);
      } catch (error) {
        setMessage("loginError", error.message, true);
      } finally {
        if (button) button.disabled = false;
      }
    });

    $("registerForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      setMessage("registerError", "");
      const button = event.submitter;
      if (button) button.disabled = true;
      try {
        const data = await api("/api/auth/register/request", {
          method: "POST",
          body: JSON.stringify({
            email: $("regEmail").value.trim(),
            username: $("regUsername").value.trim(),
            password: $("regPassword").value,
          }),
        });
        state.pendingEmail = data.email || $("regEmail").value.trim();
        state.devCode = data.dev_code || "";
        $("verifyEmail").textContent = state.pendingEmail;
        $("registerForm").hidden = true;
        $("verifyForm").hidden = false;
        $("verifyCode").value = "";
        if (state.devCode) {
          setMessage("verifyError", "开发模式：验证码是 " + state.devCode + "（真实 SMTP 不会显示）。");
        } else {
          setMessage("verifyError", "验证码已发送，请检查邮箱（包括垃圾箱）。");
        }
      } catch (error) {
        setMessage("registerError", error.message, true);
      } finally {
        if (button) button.disabled = false;
      }
    });

    $("verifyForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      setMessage("verifyError", "");
      try {
        const data = await api("/api/auth/register/verify", {
          method: "POST",
          body: JSON.stringify({ email: state.pendingEmail, code: $("verifyCode").value.trim() }),
        });
        toast("注册成功，已发放 10 元测试额度");
        showDashboard(data.user);
      } catch (error) {
        setMessage("verifyError", error.message, true);
      }
    });

    $("resendCode").addEventListener("click", async () => {
      try {
        const data = await api("/api/auth/resend", {
          method: "POST",
          body: JSON.stringify({ email: state.pendingEmail }),
        });
        state.devCode = data.dev_code || "";
        setMessage("verifyError", state.devCode ? "开发模式验证码：" + state.devCode : "验证码已重新发送。");
      } catch (error) {
        setMessage("verifyError", error.message, true);
      }
    });

    $("logoutBtn").addEventListener("click", async () => {
      try {
        await api("/api/auth/logout", { method: "POST", body: JSON.stringify({}) });
      } catch (error) {
        /* ignore */
      }
      showAuth();
      toast("已退出登录");
    });

    $("createKeyBtn").addEventListener("click", async () => {
      const button = $("createKeyBtn");
      button.disabled = true;
      try {
        const data = await api("/api/platform/keys", {
          method: "POST",
          body: JSON.stringify({ name: $("keyName").value.trim() }),
        });
        $("newKeyValue").textContent = data.key.key;
        $("newKeyBox").hidden = false;
        $("keyName").value = "";
        loadKeys();
        loadOverview();
      } catch (error) {
        toast(error.message);
      } finally {
        button.disabled = false;
      }
    });

    $("copyKeyBtn").addEventListener("click", async () => {
      const value = $("newKeyValue").textContent;
      if (!value) return;
      try {
        await navigator.clipboard.writeText(value);
        toast("已复制密钥，请妥善保存");
      } catch (error) {
        const range = document.createRange();
        range.selectNodeContents($("newKeyValue"));
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        toast("请手动复制选中的密钥");
      }
    });

    $("refreshUsage").addEventListener("click", loadUsage);
  }

  async function init() {
    bind();
    await loadMe();
  }

  document.addEventListener("DOMContentLoaded", init);
})();

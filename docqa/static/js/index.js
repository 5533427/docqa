// 问答页交互：检索预览（调优面板）+ SSE 流式问答 + 引用折叠
(() => {
  const $ = (s) => document.querySelector(s);
  const libSelect = $('#lib-select');
  const topk = $('#topk');
  const threshold = $('#threshold');
  const previewBox = $('#preview-box');
  const previewList = $('#preview-list');
  const msgList = $('#msg-list');
  const question = $('#question');
  const btnSend = $('#btn-send');
  const btnStop = $('#btn-stop');
  const btnPreview = $('#btn-preview');

  let currentLib = libSelect.value;
  let abortCtrl = null;
  let streaming = false;

  // ---------- 参数面板 ----------
  $('#topk-val').textContent = topk.value;
  $('#thr-val').textContent = threshold.value;
  topk.addEventListener('input', () => { $('#topk-val').textContent = topk.value; });
  threshold.addEventListener('input', () => { $('#thr-val').textContent = threshold.value; });
  libSelect.addEventListener('change', () => { currentLib = libSelect.value; previewBox.classList.add('d-none'); });

  function params() {
    return { library_id: Number(currentLib), top_k: Number(topk.value), threshold: Number(threshold.value) };
  }

  // ---------- 检索预览 ----------
  btnPreview.addEventListener('click', async () => {
    const q = question.value.trim();
    if (!currentLib) return alert('请先选择知识库');
    if (!q) return alert('先输入问题再预览检索');
    btnPreview.disabled = true;
    btnPreview.textContent = '检索中…';
    try {
      const resp = await fetch('/api/search/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...params(), question: q }),
      });
      const data = await resp.json();
      if (data.error) return alert(data.error);
      renderPreview(data.blocks);
    } finally {
      btnPreview.disabled = false;
      btnPreview.textContent = '🔍 检索预览（不消耗 Token）';
    }
  });

  function renderPreview(blocks) {
    previewBox.classList.remove('d-none');
    $('#hit-count').textContent = blocks.length;
    previewList.innerHTML = '';
    blocks.forEach((b) => {
      const div = document.createElement('div');
      div.className = 'form-check border rounded p-2 mb-2 preview-item';
      div.innerHTML = `
        <input class="form-check-input" type="checkbox" value="${b.id}" checked id="chk-${b.id}">
        <label class="form-check-label w-100" for="chk-${b.id}">
          <span class="badge text-bg-light">${(b.score * 100).toFixed(1)}%</span>
          <span class="small text-secondary">${b.document}</span>
          <div class="small preview-text">${escapeHtml(b.content.slice(0, 120))}${b.content.length > 120 ? '…' : ''}</div>
        </label>`;
      previewList.appendChild(div);
    });
  }

  // ---------- 消息渲染 ----------
  function addMsg(role, html) {
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    div.innerHTML = html;
    msgList.appendChild(div);
    msgList.scrollTop = msgList.scrollHeight;
    return div;
  }

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
  }

  function renderRefs(refs) {
    if (!refs || !refs.length) return '<div class="ref-empty small">未引用资料（未检索到相关内容）</div>';
    return refs.map((r, i) => `
      <details class="ref-item">
        <summary><span class="badge text-bg-primary">[${i + 1}]</span>
          ${escapeHtml(r.document)} <span class="ref-score">${(r.score * 100).toFixed(1)}% 相似</span></summary>
        <div class="ref-content small">${escapeHtml(r.content)}</div>
      </details>`).join('');
  }

  function renderAnswer(text) {
    // 极简 Markdown：段落 + 代码块 + 引用标注加粗（避免引入重型库）
    return escapeHtml(text)
      .replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>')
      .replace(/\n/g, '<br>');
  }

  // ---------- SSE 流式问答 ----------
  async function send() {
    const q = question.value.trim();
    if (!currentLib) return alert('请先选择知识库');
    if (!q) return;
    if (streaming) return;

    // 勾选的块
    const chunkIds = [...document.querySelectorAll('#preview-list input:checked')].map((i) => Number(i.value));

    // 清空欢迎区，追加消息
    const welcome = msgList.querySelector('.text-center.mt-5');
    if (welcome) welcome.remove();
    addMsg('user', `<div class="msg-bubble">${escapeHtml(q)}</div>`);

    const aiMsg = addMsg('assistant', `<div class="msg-bubble"><span class="stream-dot"></span> 思考中…</div>`);
    const bubble = aiMsg.querySelector('.msg-bubble');

    streaming = true;
    btnSend.classList.add('d-none');
    btnStop.classList.remove('d-none');

    abortCtrl = new AbortController();
    let answer = '';
    let refs = [];

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...params(), question: q, chunk_ids: chunkIds }),
        signal: abortCtrl.signal,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) >= 0) {
          const raw = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          handleEvent(raw);
        }
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        bubble.innerHTML = `<div class="text-danger">❌ ${escapeHtml(err.message)}</div>`;
      }
    } finally {
      streaming = false;
      btnSend.classList.remove('d-none');
      btnStop.classList.add('d-none');
      if (abortCtrl && abortCtrl.signal.aborted) {
        bubble.innerHTML = `<div class="text-secondary">已停止生成（本次回答未保存）</div>`;
      }
    }

    function handleEvent(raw) {
      const dataLine = raw.split('\n').find((l) => l.startsWith('data:'));
      if (!dataLine) return;
      const evt = JSON.parse(dataLine.slice(5).trim());
      if (evt.type === 'start') {
        refs = evt.refs || [];
      } else if (evt.type === 'delta') {
        answer += evt.content;
        bubble.innerHTML = renderAnswer(answer);
        msgList.scrollTop = msgList.scrollHeight;
      } else if (evt.type === 'done') {
        bubble.innerHTML = renderAnswer(evt.answer || answer);
        const refsHtml = renderRefs(evt.refs || refs);
        aiMsg.insertAdjacentHTML('beforeend', `
          <div class="refs-box mt-2">
            <div class="refs-title small">📎 引用来源（${(evt.refs || []).length} 条）</div>
            ${refsHtml}
          </div>`);
        question.value = '';
      } else if (evt.type === 'error') {
        bubble.innerHTML = `<div class="text-danger">❌ ${escapeHtml(evt.message)}</div>`;
      }
    }
  }

  // ---------- 事件 ----------
  btnSend.addEventListener('click', send);
  btnStop.addEventListener('click', () => abortCtrl && abortCtrl.abort());
  question.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') send();
  });
})();

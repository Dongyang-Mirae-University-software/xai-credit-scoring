/* 모델 검증 화면(공정성 · 모델 성능 · 통계 검증) 공통 동작: 페이지 안 탭, 표 행 → 탭, 「자세히」 팝업, SVG 그래프.
   그래프 값은 화면 코드(Python)가 API 응답으로 만든 data.charts 에서만 온다. 이 파일은 그리기만 한다. */
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const C = {ink: '#0F1B2D', ink2: '#3A4456', ink3: '#5B6577', grid: '#EDF1F6', axis: '#CDD5E0',
             base: '#8A94A6', accent: '#1F4FD8', ok: '#0E7C5A', failText: '#A61E1E'};

  function svgBox(el) {
    const w = el.clientWidth || 300, h = Math.max(el.clientHeight || 200, 150);
    el.innerHTML = '';
    const s = document.createElementNS(NS, 'svg');
    s.setAttribute('width', w); s.setAttribute('height', h); s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.style.display = 'block';
    el.appendChild(s);
    return {s, w, h};
  }
  function add(s, tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    s.appendChild(e);
    return e;
  }
  function tip(e, text) { const t = document.createElementNS(NS, 'title'); t.textContent = text; e.appendChild(t); }
  const HALO = {stroke: '#fff', 'stroke-width': 3, 'paint-order': 'stroke', 'stroke-linejoin': 'round'};
  const path = (pts, X, Y) => pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]) + ' ' + Y(p[1])).join('');

  const draw = {
    /* ROC · PR 곡선. o: {series:[{x,y,c,wd,name}], xl, yl, xs, ys, ref:[[x,y],..], pt:[x,y], ptLabel, ptDy} */
    line(el, o) {
      const {s, w, h} = svgBox(el), m = {l: 46, r: 12, t: 10, b: 36};
      const X = v => m.l + v * (w - m.l - m.r), Y = v => h - m.b - v * (h - m.t - m.b);
      for (let i = 0; i <= 5; i++) {
        const v = i / 5;
        add(s, 'line', {x1: X(0), x2: X(1), y1: Y(v), y2: Y(v), stroke: C.grid});
        add(s, 'text', {x: m.l - 7, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: C.ink3}, v.toFixed(1));
        add(s, 'text', {x: X(v), y: h - m.b + 15, 'text-anchor': 'middle', 'font-size': 11, fill: C.ink3}, v.toFixed(1));
      }
      add(s, 'text', {x: X(.5), y: h - 4, 'text-anchor': 'middle', 'font-size': 12, fill: C.ink2}, o.xl);
      add(s, 'text', {x: 12, y: Y(.5), 'text-anchor': 'middle', 'font-size': 12, fill: C.ink2, transform: `rotate(-90 12 ${Y(.5)})`}, o.yl);
      if (o.ref) add(s, 'path', {d: path(o.ref, X, Y), stroke: C.base, 'stroke-dasharray': '4 4', fill: 'none'});
      (o.series || []).forEach(sr => {
        add(s, 'path', {d: path(sr.x.map((x, i) => [x, sr.y[i]]), X, Y), stroke: sr.c, 'stroke-width': sr.wd || 2, fill: 'none'});
        sr.x.forEach((x, i) => tip(add(s, 'circle', {cx: X(x), cy: Y(sr.y[i]), r: 6, fill: 'transparent'}),
          `${sr.name}\n${o.xs} ${x.toFixed(2)}\n${o.ys} ${sr.y[i].toFixed(2)}`));
      });
      if (o.pt) {
        tip(add(s, 'circle', {cx: X(o.pt[0]), cy: Y(o.pt[1]), r: 5, fill: '#fff', stroke: C.ink, 'stroke-width': 2}),
          `현재 승인 기준점\n${o.xs} ${o.pt[0].toFixed(3)}\n${o.ys} ${o.pt[1].toFixed(3)}`);
        add(s, 'text', {x: X(o.pt[0]) + 10, y: Y(o.pt[1]) + (o.ptDy || 15), 'font-size': 12, fill: C.ink, ...HALO}, o.ptLabel);
      }
    },

    /* 공정성 보정 전후 막대. o: {panels:[{title, sub, top, band:[lo,hi], one, ticks, items:[[이름, 전, 후, 전 글자, 후 글자, 전 미달]], foot, share}]} */
    fair(el, o) {
      const {s, w, h} = svgBox(el), m = {t: 50, b: 38}, gap = 24, ch = h - m.t - m.b;
      const total = o.panels.reduce((a, P) => a + (P.share || 1), 0);
      let x0 = 0;
      o.panels.forEach(P => {
        const pw = (w - gap * (o.panels.length - 1)) * (P.share || 1) / total;
        const Y = v => m.t + ch - Math.min(v, P.top) / P.top * ch, L = x0 + 30, R = x0 + pw - 4;
        add(s, 'text', {x: x0, y: 14, 'font-size': 13.5, 'font-weight': 700, fill: C.ink}, P.title);
        add(s, 'text', {x: x0, y: 30, 'font-size': 11.5, fill: C.ink3}, P.sub);
        add(s, 'rect', {x: L, y: Y(P.band[1]), width: R - L, height: Y(P.band[0]) - Y(P.band[1]), fill: 'rgba(14,124,90,.10)'});
        P.band.forEach(v => { if (v > 0) add(s, 'line', {x1: L, x2: R, y1: Y(v), y2: Y(v), stroke: C.ok, 'stroke-dasharray': '4 3'}); });
        if (P.one) add(s, 'line', {x1: L, x2: R, y1: Y(1), y2: Y(1), stroke: C.ink2, 'stroke-dasharray': '2 3'});
        P.ticks.forEach(v => add(s, 'text', {x: L - 6, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: C.ink3},
          P.top > 1 ? v.toFixed(1) : v.toFixed(2)));
        add(s, 'line', {x1: L, x2: R, y1: Y(0), y2: Y(0), stroke: C.axis});
        const gw = (R - L) / P.items.length, bw = Math.min(30, gw / 3.4);
        P.items.forEach(([nm, b, a, bt, at, bad], i) => {
          const cx = L + gw * (i + .5);
          if (b != null) tip(add(s, 'rect', {x: cx - bw - 4, y: Y(b), width: bw, height: Math.max(Y(0) - Y(b), 1), rx: 3, fill: C.base}), `보정 전 ${nm} ${b.toFixed(3)}`);
          if (a != null) tip(add(s, 'rect', {x: cx + 4, y: Y(a), width: bw, height: Math.max(Y(0) - Y(a), 1), rx: 3, fill: C.accent}), `보정 후 ${nm} ${a.toFixed(3)}`);
          if (b != null) {
            if (bad) add(s, 'text', {x: cx - bw / 2 - 4, y: Y(b) - 19, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: C.failText, ...HALO}, '미달');
            add(s, 'text', {x: cx - bw / 2 - 4, y: Y(b) - 6, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: bad ? C.failText : C.ink2, ...HALO}, bt);
          }
          if (a != null) add(s, 'text', {x: cx + bw / 2 + 4, y: Y(a) - 6, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: C.ink, ...HALO}, at);
          add(s, 'text', {x: cx, y: h - m.b + 17, 'text-anchor': 'middle', 'font-size': 12, fill: C.ink2}, nm);
        });
        add(s, 'text', {x: (L + R) / 2, y: h - 3, 'text-anchor': 'middle', 'font-size': 11, fill: C.ink3}, P.foot);
        x0 += pw + gap;
      });
    },

    /* 그룹별 평균 + 95% 신뢰구간. o: {rows:[[이름, 평균, 아래, 위, 강조]], lo, hi} */
    ci(el, o) {
      const {s, w, h} = svgBox(el), m = {l: 132, r: 56, t: 22, b: 24}, lo = o.lo, hi = o.hi;
      const X = v => m.l + (v - lo) / (hi - lo) * (w - m.l - m.r), rh = (h - m.t - m.b) / o.rows.length;
      const n = Math.round((hi - lo) / .01);
      for (let k = 0; k <= n; k++) {
        const v = lo + k * .01, x = X(v);
        add(s, 'line', {x1: x, x2: x, y1: m.t, y2: h - m.b, stroke: C.grid});
        add(s, 'text', {x, y: h - m.b + 16, 'text-anchor': 'middle', 'font-size': 11, fill: C.ink3}, v.toFixed(2));
      }
      o.rows.forEach(([nm, mean, l, u, best], i) => {
        const y = m.t + rh * (i + .5), c = best ? C.accent : C.base;
        add(s, 'text', {x: m.l - 12, y: y + 5, 'text-anchor': 'end', 'font-size': 13, fill: best ? C.ink : C.ink2, 'font-weight': best ? 700 : 400}, nm);
        add(s, 'line', {x1: X(l), x2: X(u), y1: y, y2: y, stroke: c, 'stroke-width': 3, 'stroke-linecap': 'round'});
        tip(add(s, 'circle', {cx: X(mean), cy: y, r: 7, fill: c}), `${nm}\n평균 AUC ${mean.toFixed(4)}\n95% 신뢰구간 ${l.toFixed(4)} ~ ${u.toFixed(4)}`);
        add(s, 'text', {x: X(u) + 10, y: y + 5, 'font-size': 13, 'font-weight': 700, fill: C.ink}, mean.toFixed(3));
      });
      add(s, 'text', {x: w - m.r, y: 12, 'text-anchor': 'end', 'font-size': 11, fill: C.ink3}, '평균 AUC (Fold별) →');
    },

    /* Two-way 교호작용. o: {lo, hi, step, configs:[이름], series:[{name, means, err, color, dash, label, labelColor}]} */
    tw(el, o) {
      const {s, w, h} = svgBox(el), m = {l: 46, r: 130, t: 16, b: 34}, lo = o.lo, hi = o.hi;
      const Y = v => m.t + (hi - v) / (hi - lo) * (h - m.t - m.b);
      const last = Math.max(o.configs.length - 1, 1), X = i => m.l + 50 + i / last * (w - m.l - m.r - 100);
      const n = Math.round((hi - lo) / o.step);
      for (let k = 0; k <= n; k++) {
        const v = lo + k * o.step;
        add(s, 'line', {x1: m.l, x2: w - m.r + 40, y1: Y(v), y2: Y(v), stroke: C.grid});
        add(s, 'text', {x: m.l - 7, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: C.ink3}, v.toFixed(2));
      }
      o.configs.forEach((t, i) => add(s, 'text', {x: X(i), y: h - 10, 'text-anchor': 'middle', 'font-size': 12.5, fill: C.ink2}, t));
      o.series.forEach(sr => {
        add(s, 'path', {d: path(sr.means.map((v, i) => [i, v]), X, Y), stroke: sr.color, 'stroke-width': 2.5, 'stroke-dasharray': sr.dash || '', fill: 'none'});
        sr.means.forEach((v, i) => {
          const e = sr.err[i] || 0;
          add(s, 'line', {x1: X(i), x2: X(i), y1: Y(v + e), y2: Y(v - e), stroke: sr.color, 'stroke-width': 1.5});
          tip(add(s, 'circle', {cx: X(i), cy: Y(v), r: 5.5, fill: sr.color}), `${sr.name} · ${o.configs[i]}\n평균 AUC ${v.toFixed(3)}`);
          add(s, 'text', {x: X(i) + (i ? 10 : -10), y: Y(v) + 4, 'text-anchor': i ? 'start' : 'end', 'font-size': 12.5, 'font-weight': 700, fill: C.ink, ...HALO}, v.toFixed(3));
        });
        const lv = sr.means[sr.means.length - 1];
        add(s, 'text', {x: X(sr.means.length - 1) + 56, y: Y(lv) + 4, 'font-size': 12.5, 'font-weight': 700, fill: sr.labelColor || sr.color}, sr.label);
      });
    },
  };

  function drawVisible(root, charts) {
    for (const id in charts) {
      const el = root.querySelector('#' + id), cfg = charts[id];
      if (el && el.offsetParent !== null && draw[cfg.type]) draw[cfg.type](el, cfg);
    }
  }

  function setup(root, data) {
    if (root.dataset.mvReady) return;
    root.dataset.mvReady = '1';
    const charts = data.charts || {};
    const redraw = () => requestAnimationFrame(() => drawVisible(root, charts));
    const show = (group, tab) => {
      root.querySelectorAll(`.tabs[data-group="${group}"] .tab`).forEach(t => t.classList.toggle('on', t.dataset.tab === tab));
      root.querySelectorAll(`.panel[data-group="${group}"]`).forEach(p => p.classList.toggle('on', p.id === tab));
      root.querySelectorAll(`tr[data-group="${group}"]`).forEach(r => r.classList.toggle('sel', r.dataset.tab === tab));
      redraw();
    };
    root.addEventListener('click', e => {
      const tab = e.target.closest('.tab');
      if (tab && tab.closest('.tabs')) { show(tab.closest('.tabs').dataset.group, tab.dataset.tab); return; }
      const row = e.target.closest('tr[data-tab]');
      if (row) { show(row.dataset.group, row.dataset.tab); return; }
      const open = e.target.closest('[data-open]');
      if (open) { const m = root.querySelector('#' + open.dataset.open); if (m) m.classList.add('on'); return; }
      const close = e.target.closest('[data-close]');
      if (close) { close.closest('.modal').classList.remove('on'); return; }
      if (e.target.classList.contains('modal')) e.target.classList.remove('on');
    });
    if (window.ResizeObserver) {
      let t;
      new ResizeObserver(() => { clearTimeout(t); t = setTimeout(redraw, 60); }).observe(root);
    }
    redraw();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(redraw);
  }

  function init(rootId, data) {
    let tries = 0;
    (function attempt() {
      const root = document.getElementById(rootId);
      if (root) setup(root, data);
      else if (tries++ < 100) setTimeout(attempt, 30);
    })();
  }

  if (!window.__mvEscBound) {
    window.__mvEscBound = true;
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') document.querySelectorAll('.mv .modal.on').forEach(m => m.classList.remove('on'));
    });
  }
  window.MVUI = {init};
})();

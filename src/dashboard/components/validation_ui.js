/* 모델 검증 화면(공정성 · 모델 성능 · 통계 검증) 공통 동작: 토글(검증 1 / 2), 「자세히」 팝업, SVG 그래프 (#182 모델 검증 2안).
   그래프 값은 화면 코드(Python)가 API 응답으로 만든 data.charts 에서만 온다. 이 파일은 그리기만 한다. */
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const C = {ink: '#191F28', ink2: '#4E5968', ink3: '#8B95A1', grid: '#F0F2F4', axis: '#E5E8EB',
             barB: '#C9CED4', base: '#B0B8C1', ref: '#C9CED4', accent: '#3182F6', ok: '#03A55F', okBand: '#DDF5E9',
             red: '#E42939'};
  const FONT = "'Noto Sans KR', 'Malgun Gothic', sans-serif";

  function svgBox(el) {
    const w = el.clientWidth || 300, h = Math.max(el.clientHeight || 200, 60);
    el.innerHTML = '';
    const s = document.createElementNS(NS, 'svg');
    s.setAttribute('width', w); s.setAttribute('height', h); s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.setAttribute('font-family', FONT);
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
  const path = (pts, X, Y) => pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('');

  const draw = {
    /* ROC · PR 곡선. o: {series:[{x,y,c,wd,name}], xl, yl, xs, ys, ref:[[x,y],..], pt:[x,y]} */
    line(el, o) {
      const {s, w, h} = svgBox(el), m = {l: 44, r: 10, t: 8, b: 40};
      const X = v => m.l + v * (w - m.l - m.r), Y = v => h - m.b - v * (h - m.t - m.b);
      for (let i = 0; i <= 5; i++) {
        const v = i / 5;
        add(s, 'line', {x1: X(0), x2: X(1), y1: Y(v), y2: Y(v), stroke: '#EEF0F2'});
        add(s, 'text', {x: m.l - 6, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 10, fill: C.ink3}, v.toFixed(1));
        add(s, 'text', {x: X(v), y: h - m.b + 15, 'text-anchor': 'middle', 'font-size': 10, fill: C.ink3}, v.toFixed(1));
      }
      add(s, 'text', {x: X(.5), y: h - 4, 'text-anchor': 'middle', 'font-size': 11, fill: C.ink2}, o.xl);
      // 세로축 제목: x 14 (11 이면 글자 윗부분이 그림 왼쪽 밖으로 2px 나가 잘림)
      add(s, 'text', {x: 14, y: Y(.5), 'text-anchor': 'middle', 'font-size': 11, fill: C.ink2, transform: `rotate(-90 14 ${Y(.5)})`}, o.yl);
      if (o.ref) add(s, 'path', {d: path(o.ref, X, Y), stroke: C.ref, 'stroke-dasharray': '4 4', fill: 'none'});
      (o.series || []).forEach(sr => {
        add(s, 'path', {d: path(sr.x.map((x, i) => [x, sr.y[i]]), X, Y), stroke: sr.c, 'stroke-width': sr.wd || 2, fill: 'none', 'stroke-linejoin': 'round'});
        sr.x.forEach((x, i) => tip(add(s, 'circle', {cx: X(x), cy: Y(sr.y[i]), r: 6, fill: 'transparent'}),
          `${sr.name}\n${o.xs} ${x.toFixed(2)}\n${o.ys} ${sr.y[i].toFixed(2)}`));
      });
      if (o.refLabel) add(s, 'text', {x: X(o.refLabel.x), y: Y(o.refLabel.y) + (o.refLabel.dy || 0), 'font-size': 11,
        fill: C.ink3, 'text-anchor': o.refLabel.anchor || 'start', ...HALO}, o.refLabel.text);
      if (o.pt) tip(add(s, 'circle', {cx: X(o.pt[0]), cy: Y(o.pt[1]), r: 6, fill: C.red, stroke: '#fff', 'stroke-width': 2}),
        `현재 승인 기준\n${o.xs} ${o.pt[0].toFixed(3)}\n${o.ys} ${o.pt[1].toFixed(3)}`);
      /* 지금 승인 기준 점 옆 설명 (#224): 곡선 위 한 점이 실제 심사 결과라는 걸 보여 준다 */
      if (o.pt && o.ptLabel) {
        /* ptLabelAt: 곡선과 겹치면 빈 자리(데이터 좌표)에 글을 두고 점까지 가는 선을 긋는다 */
        const at = o.ptLabelAt, right = at ? false : o.pt[0] < 0.55;
        const px = at ? X(at[0]) : X(o.pt[0]) + (right ? 12 : -12), py = at ? Y(at[1]) : Y(o.pt[1]) + 18;
        if (at) add(s, 'line', {x1: X(o.pt[0]), y1: Y(o.pt[1]), x2: px - 4, y2: py + 4, stroke: C.red, 'stroke-width': 1});
        o.ptLabel.forEach((t, i) => add(s, 'text', {x: px, y: py + i * 15, 'font-size': 12, 'font-weight': i ? 400 : 700,
          fill: i ? C.ink2 : C.red, 'text-anchor': right || at ? (at ? 'end' : 'start') : 'end', ...HALO}, t));
      }
    },

    /* 집단별 승인율 세로 막대 (보정 전 회색 · 보정 후 파랑).
       o: {groups:[{name, b, a}], attrs:[{label, n}], line, lo, hi} — 값은 % (0~100), b 가 없으면 막대 하나 */
    colbars(el, o) {
      // 속성 이름이 없으면(성별 · 나이 카드를 따로 그릴 때) 아래 여백을 줄인다
      const {s, w, h} = svgBox(el), m = {l: 42, r: 8, t: 18, b: o.attrs.some(a => a.label) ? 44 : 26};
      const lo = o.lo, hi = o.hi, base = h - m.b, Y = v => base - (Math.max(v, lo) - lo) / (hi - lo) * (base - m.t);
      // 눈금 간격: o.step (기본 10). 막대 위에 값이 있는 좁은 그래프는 50 으로 넘겨 글자가 붙지 않게 한다
      for (let v = lo; v <= hi + 1e-9; v += (o.step || 10)) {
        add(s, 'line', {x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v), stroke: C.grid});
        add(s, 'text', {x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: C.ink3}, `${v}%`);
      }
      // 속성 사이에 빈 칸 0.7개를 두고 집단을 고르게 놓는다
      const gapU = 0.7, units = o.groups.length + gapU * (o.attrs.length - 1), slot = (w - m.l - m.r) / units;
      const two = o.groups.some(g => g.b != null), bw = Math.min(o.attrs.length > 1 ? 26 : 40, slot / (two ? 3.4 : 2.4));
      let x = m.l, gi = 0;
      const xs = [], seps = [], heads = [];
      o.attrs.forEach((at, ai) => {
        const start = x;
        for (let k = 0; k < at.n; k++, gi++) { xs.push(x + slot / 2); x += slot; }
        heads.push([(start + x) / 2, at.label]);
        if (ai < o.attrs.length - 1) { seps.push(x + slot * gapU / 2); x += slot * gapU; }
      });
      seps.forEach(sx => add(s, 'line', {x1: sx, x2: sx, y1: m.t, y2: base + 24, stroke: C.axis}));
      o.groups.forEach((g, i) => {
        const cx = xs[i];
        if (g.b != null) {
          tip(add(s, 'rect', {x: cx - bw - 2, y: Y(g.b), width: bw, height: Math.max(base - Y(g.b), 1), rx: 4, fill: C.barB}), `보정 전 ${g.name} ${g.b.toFixed(1)}%`);
          // 막대가 좁으면 보정 전 값 글자가 보정 후 값과 겹치므로 생략한다 (마우스를 올리면 보임)
          if (bw >= 22) add(s, 'text', {x: cx - bw / 2 - 2, y: Y(g.b) - 6, 'text-anchor': 'middle', 'font-size': 11, fill: C.ink3, ...HALO}, g.b.toFixed(1));
        }
        const ax = g.b != null ? cx + 2 : cx - bw / 2;
        tip(add(s, 'rect', {x: ax, y: Y(g.a), width: bw, height: Math.max(base - Y(g.a), 1), rx: 4, fill: C.accent}), `${g.b != null ? '보정 후 ' : ''}${g.name} ${g.a.toFixed(1)}%`);
        add(s, 'text', {x: ax + bw / 2, y: Y(g.a) - 6, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: C.ink, ...HALO}, g.a.toFixed(1));
        add(s, 'text', {x: cx, y: base + 18, 'text-anchor': 'middle', 'font-size': 12, fill: C.ink2}, g.name);
      });
      if (o.line != null) add(s, 'line', {x1: m.l, x2: w - m.r, y1: Y(o.line), y2: Y(o.line), stroke: C.ink, 'stroke-dasharray': '4 4', 'stroke-width': 1.2});
      if (o.line != null && o.lineLabel) add(s, 'text', {x: w - m.r, y: Y(o.line) - 6, 'text-anchor': 'end', 'font-size': 11, 'font-weight': 700, fill: C.ink2, ...HALO}, o.lineLabel);
      heads.forEach(([hx, t]) => add(s, 'text', {x: hx, y: base + 38, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: C.ink}, t));
    },

    /* DI 범위: 축 위 기준 칸(초록), 보정 전(빈 점) → 보정 후(파랑 점).
       o: {rows:[{label, b, a, bt, at, bfail}], band:[lo,hi], lo, hi, ticks} */
    dirange(el, o) {
      const {s, w, h} = svgBox(el), rowH = h / o.rows.length, L = 20, R = w - 20;
      const X = v => L + (Math.min(Math.max(v, o.lo), o.hi) - o.lo) / (o.hi - o.lo) * (R - L);
      const defs = add(s, 'defs', {});
      const mk = add(defs, 'marker', {id: 'mvArrow', markerWidth: 6, markerHeight: 6, refX: 5, refY: 3, orient: 'auto'});
      add(mk, 'path', {d: 'M0 0L6 3L0 6z', fill: C.accent});
      o.rows.forEach((r, i) => {
        // 줄 이름 → 축 → 눈금 숫자, 다음 줄 이름과는 눈금 아래로 20px 이상 띄운다
        const y0 = i * rowH, ty = y0 + 44;
        add(s, 'text', {x: 0, y: y0 + 14, 'font-size': 13, 'font-weight': 500, fill: C.ink3}, r.label);
        add(s, 'line', {x1: L, x2: R, y1: ty, y2: ty, stroke: C.axis, 'stroke-width': 2});
        add(s, 'rect', {x: X(o.band[0]), y: ty - 7, width: X(o.band[1]) - X(o.band[0]), height: 14, rx: 7, fill: C.okBand});
        o.ticks.forEach(v => add(s, 'text', {x: X(v), y: ty + 22, 'text-anchor': 'middle', 'font-size': 10, fill: C.ink3}, String(v)));
        const close = r.b != null && Math.abs(X(r.b) - X(r.a)) < 64;
        const bc = r.bfail ? C.red : C.ink3;
        if (r.b != null) {
          if (!close && Math.abs(X(r.b) - X(r.a)) > 22)
            add(s, 'path', {d: `M${X(r.b) + (r.b > r.a ? -10 : 10)} ${ty} L${X(r.a) + (r.b > r.a ? 12 : -12)} ${ty}`, stroke: C.accent, 'stroke-width': 1.5, 'stroke-dasharray': '3 3', 'marker-end': 'url(#mvArrow)'});
          tip(add(s, 'circle', {cx: X(r.b), cy: ty, r: 7, fill: '#fff', stroke: bc, 'stroke-width': 2.5}), `보정 전 ${r.label} ${r.bt}`);
          if (!close && o.labels !== false) add(s, 'text', {x: X(r.b), y: ty - 15, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: bc, ...HALO}, `보정 전 ${r.bt}`);
        }
        tip(add(s, 'circle', {cx: X(r.a), cy: ty, r: 7, fill: C.accent, stroke: '#fff', 'stroke-width': 2}), `${r.b != null ? '보정 후 ' : ''}${r.label} ${r.at}`);
        if (o.labels === false) {
          // 값은 다른 카드에 있으므로 점만 (마우스를 올리면 값이 보임)
        } else if (close) {
          // 두 점이 붙어 있으면 라벨을 한 줄로: '보정 후 0.99 · 보정 전 1.00' (두 점 가운데 위)
          const t = add(s, 'text', {x: (X(r.a) + X(r.b)) / 2, y: ty - 15, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, ...HALO});
          add(t, 'tspan', {fill: C.accent}, `보정 후 ${r.at}`);
          add(t, 'tspan', {fill: C.ink3}, ' · ');
          add(t, 'tspan', {fill: bc}, `보정 전 ${r.bt}`);
        } else {
          add(s, 'text', {x: X(r.a), y: ty - 15, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: C.accent, ...HALO},
            `${r.b != null ? '보정 후 ' : ''}${r.at}`);
        }
      });
    },

    /* Equalized Odds: TPR · FPR 차이 가로 막대 (보정 전 회색 / 보정 후 파랑), 기준 점선.
       o: {rows:[{label, b, a, bt, at}], max, top} */
    eo(el, o) {
      const {s, w, h} = svgBox(el), L = 170, R = w - 44, X = v => L + Math.min(v, o.top) / o.top * (R - L);
      const rowH = (h - 24) / o.rows.length;
      add(s, 'line', {x1: X(o.max), x2: X(o.max), y1: 4, y2: h - 4, stroke: C.ok, 'stroke-dasharray': '4 3'});
      add(s, 'text', {x: X(o.max) + 4, y: 14, 'font-size': 11, fill: C.ok}, `기준 ${o.max.toFixed(2)}`);
      o.rows.forEach((r, i) => {
        const y = 24 + i * rowH + rowH / 2 - 12;
        add(s, 'text', {x: 0, y: y + 16, 'font-size': 12, fill: C.ink2}, r.label);
        if (r.b != null) {
          tip(add(s, 'rect', {x: L, y, width: Math.max(X(r.b) - L, 2), height: 10, rx: 5, fill: C.barB}), `보정 전 ${r.label} ${r.bt}`);
          add(s, 'text', {x: X(r.b) + 6, y: y + 9, 'font-size': 11, fill: C.ink3}, r.bt);
        }
        const ay = r.b != null ? y + 14 : y + 7;
        tip(add(s, 'rect', {x: L, y: ay, width: Math.max(X(r.a) - L, 2), height: 10, rx: 5, fill: C.accent}), `${r.b != null ? '보정 후 ' : ''}${r.label} ${r.at}`);
        add(s, 'text', {x: X(r.a) + 6, y: ay + 9, 'font-size': 11, 'font-weight': 700, fill: C.ink}, r.at);
      });
    },

    /* 그룹별 평균 + 95% 신뢰구간. o: {rows:[[이름, 평균, 아래, 위, 강조]], lo, hi} */
    ci(el, o) {
      const {s, w, h} = svgBox(el), m = {l: 150, r: 60, t: 4, b: 22}, lo = o.lo, hi = o.hi;
      const X = v => m.l + (v - lo) / (hi - lo) * (w - m.l - m.r), rh = (h - m.t - m.b) / o.rows.length;
      const step = (hi - lo) > 0.06 ? 0.02 : 0.01, n = Math.round((hi - lo) / step);
      for (let k = 0; k <= n; k++) {
        const v = lo + k * step, x = X(v);
        add(s, 'line', {x1: x, x2: x, y1: m.t, y2: h - m.b, stroke: C.grid});
        add(s, 'text', {x, y: h - m.b + 15, 'text-anchor': 'middle', 'font-size': 10, fill: C.ink3}, v.toFixed(2));
      }
      o.rows.forEach(([nm, mean, l, u, best], i) => {
        const y = m.t + rh * (i + .5), c = best ? C.accent : C.ink3;
        add(s, 'text', {x: 0, y: y + 4, 'font-size': 12, fill: C.ink2, 'font-weight': best ? 700 : 400}, nm);
        add(s, 'line', {x1: X(l), x2: X(u), y1: y, y2: y, stroke: c, 'stroke-width': 3, 'stroke-linecap': 'round'});
        tip(add(s, 'circle', {cx: X(mean), cy: y, r: 6, fill: c, stroke: '#fff', 'stroke-width': 2}), `${nm}\n평균 AUC ${mean.toFixed(4)}\n95% 신뢰구간 ${l.toFixed(4)} ~ ${u.toFixed(4)}`);
        add(s, 'text', {x: X(u) + 10, y: y + 4, 'font-size': 12, 'font-weight': 700, fill: C.ink}, mean.toFixed(3));
      });
    },

    /* Two-way 교호작용 (보너스 과제). o: {lo, hi, step, configs:[이름], series:[{name, means, err, color, dash, label, labelColor}]} */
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
      redraw();
    };
    root.addEventListener('click', e => {
      const tab = e.target.closest('.tab');
      if (tab && tab.closest('.tabs')) { show(tab.closest('.tabs').dataset.group, tab.dataset.tab); return; }
      const open = e.target.closest('[data-open]');
      if (open) { const m = root.querySelector('#' + open.dataset.open); if (m) m.classList.add('on'); return; }
      const close = e.target.closest('[data-close]');
      if (close) { close.closest('.modal').classList.remove('on'); return; }
      if (e.target.classList.contains('modal')) e.target.classList.remove('on');
    });
    // 보너스 과제를 펼치면 그 안의 차트를 그린다 (접혀 있을 때는 drawVisible 이 건너뜀)
    // 펼치면 그 접기를 화면 맨 위로 올려 내용 전체가 한 화면에 보이게 한다 (#228)
    root.addEventListener('toggle', e => {
      if (!e.target.classList.contains('bonus')) return;
      redraw();
      if (e.target.open) e.target.scrollIntoView({behavior: 'smooth', block: 'start'});
    }, true);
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

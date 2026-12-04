"""
ember_candle.py — тёмная ASCII-сцена: свечу поджигаешь сам, огнём на курсоре.

Зажми ЛКМ — на курсоре появится огонёк. Поднеси его к фитилю — свеча
загорится. Погорев немного, она начнёт шататься, упадёт набок и подожжёт
всё вокруг: низкий костёр по центру сцены, который потом прогорает и гаснет.
После этого свеча снова стоит на месте и ждёт, пока её подожгут.

Установка:   pip install pygame numpy
Запуск:      python ember_candle.py
             python ember_candle.py "let the world burn for u"   <- надпись из углей (по желанию)

Управление:
    ЛКМ (держать)   — огонь на курсоре; поднеси к фитилю, чтобы поджечь
    мышь рядом      — пламя отклоняется от резкого движения
    Space           — поджечь без мыши
    F               — уронить свечу сразу
    R               — сначала
    G               — глитч
    P / F12         — скриншот
    Esc             — выход
"""

import math
import sys

import numpy as np

from ascii_engine import blur, make_fbm, mix, rgb, run, sample, smoothstep

# огонь: чёрный - бордо - красный - оранжевый - янтарь (без кислотно-белого)
FIRE_STOPS = [(0.00, rgb(0, 0, 0)), (0.20, rgb(55, 4, 2)), (0.40, rgb(140, 20, 6)),
              (0.60, rgb(215, 70, 12)), (0.80, rgb(250, 150, 40)), (1.00, rgb(255, 222, 150))]
WAX_DARK = rgb(30, 10, 6)
WAX = rgb(200, 132, 92)
WAX_GLOW = rgb(255, 150, 60)
CHAR = rgb(40, 10, 6)
BLUE = rgb(50, 90, 230)
SMOKE = rgb(115, 104, 100)

BURN_TIME = 9.0      # сколько свеча стоит и горит, прежде чем начать шататься
WOBBLE_TIME = 2.2
FIRE_TIME = 11.0     # сколько полыхает костёр
FIRE_EDGE = 8        # насколько костёр заходит за края экрана (в клетках)


def fire_color(h):
    h = np.clip(h, 0, 1)
    out = np.zeros(h.shape + (3,), np.float32)
    for (a, ca), (b, cb) in zip(FIRE_STOPS[:-1], FIRE_STOPS[1:]):
        m = (h >= a) & (h <= b)
        t = ((h - a) / (b - a))[m][:, None]
        out[m] = ca * (1 - t) + cb * t
    return out


class EmberCandle:
    TITLE = "Candle - Ember"
    COLS, ROWS = 224, 96
    CELL_W, CELL_H = 6, 10
    RAMP = " .'`,:;-~^+*=!|/ilrxzcoaesvnuXKAHN#%&@"

    def __init__(self, caption=""):
        self.caption = caption
        self.banner = f"[ENGINE] Candle - Ember :: hold LMB to carry fire ({self.COLS * self.ROWS:,} glyphs)"
        C, R = self.COLS, self.ROWS
        self.asp = self.CELL_W / self.CELL_H                    # ширина клетки в «строках»
        self.col = np.arange(C, dtype=np.float32)[None, :].repeat(R, 0)
        self.row = np.arange(R, dtype=np.float32)[:, None].repeat(C, 1)
        self.tex = make_fbm(256, 4, 8, seed=5)
        self.tex_fine = make_fbm(256, 3, 32, seed=9)
        self.rng = np.random.default_rng()
        self.heat = np.zeros((R, C), np.float32)
        self.text_mask = None

        # геометрия (в «строках»: 1 единица = высота клетки)
        self.base_row = R - 14                                  # линия стола
        self.Rw = 7.6                                           # радиус свечи
        self.Hc = 25.0                                          # высота свечи
        self.e = self.Rw * 0.30                                 # «эллипс» верха/низа (взгляд чуть сверху)
        lying_len = self.Hc / self.asp                          # длина лежащей свечи в клетках
        # ставим так, чтобы упавшая свеча легла по центру экрана
        self.cx0 = C / 2 - lying_len / 2 + self.Rw / self.asp * 0.5
        self.drip_seed = self.rng.random(64).astype(np.float32)

        self.glitch = 0.0
        self.glitch_seed = 0
        self.reset()

    def setup(self, renderer):
        self.ren = renderer
        if self.caption:
            self._build_text()

    def _build_text(self):
        import pygame
        C, R = self.COLS, self.ROWS
        font = None
        for name in ("impact", "arialblack", "consolas", "dejavusans"):
            p = pygame.font.match_font(name, bold=True)
            if p:
                font = pygame.font.Font(p, 16)
                break
        font = font or pygame.font.Font(None, 22)
        surf = font.render(self.caption, True, (255, 255, 255))
        w = int(surf.get_width() / self.asp * 0.85)
        h = surf.get_height()
        if w > C - 60:
            s = (C - 60) / w
            w, h = int(w * s), max(5, int(h * s))
        surf = pygame.transform.smoothscale(surf, (w, h))
        a = pygame.surfarray.array_alpha(surf).T.astype(np.float32) / 255
        mask = np.zeros((R, C), np.float32)
        y0, x0 = int(R * 0.16), (C - w) // 2
        mask[y0:y0 + h, x0:x0 + w] = a
        self.text_mask = mask

    # ------------------------------------------------------------------ state
    def reset(self):
        self.t = 0.0
        self.phase = "idle"
        self.phase_t = 0.0
        self.flame = 0.0
        self.lean = 0.0
        self.theta = 0.0            # наклон свечи (0 — стоит, pi/2 — лежит вправо)
        self.omega = 0.0
        self.fire = 0.0             # сила костра 0..1
        self.fire_cx = self.COLS / 2
        self.spread = 0.0
        self.char = 0.0             # насколько свеча обуглилась
        self.fade = 0.0             # затемнение при перезапуске (0 — нет)
        self.fade_in = 1.0
        self.heat[:] = 0
        self.sparks = np.zeros((0, 5), np.float32)
        self.smoke = np.zeros((0, 4), np.float32)
        self.hand = 0.0             # огонь на курсоре 0..1
        self.hand_pos = (0.0, 0.0)
        self.hand_lean = 0.0
        self.touch = 0.0
        self.last_mouse = None
        self.decay = 0.075          # остывание огня: меньше -> выше пламя
        self.flame_override = None  # внешнее управление огоньком (для монтажа)

    def set_phase(self, p):
        self.phase, self.phase_t = p, 0.0

    def ignite(self):
        if self.phase == "idle":
            self.set_phase("ignite")
            self._emit(*self.wick_cell(), 14, 1.2, 20)

    def on_key(self, key):
        import pygame
        if key == pygame.K_SPACE:
            self.ignite()
        elif key == pygame.K_f:
            if self.phase in ("idle", "ignite", "burn"):
                if self.phase == "idle":
                    self.flame = 1.0
                self.set_phase("wobble")
                self.phase_t = WOBBLE_TIME * 0.7
        elif key == pygame.K_r:
            self.reset()
        elif key == pygame.K_g:
            self.glitch, self.glitch_seed = 1.0, int(self.rng.integers(1 << 30))

    def on_click(self, mouse):
        pass

    # ------------------------------------------------------------------ geometry
    def frame_vectors(self):
        """Ось свечи a, нормаль n и центр основания B — в мировых «строках»
        (X = col*asp, Y = высота над столом)."""
        th = self.theta
        a = (math.sin(th), math.cos(th))
        n = (math.cos(th), -math.sin(th))
        pivot = (self.cx0 * self.asp + self.Rw, 0.0)            # правый нижний угол — ось падения
        B = (pivot[0] - self.Rw * math.cos(th), self.Rw * math.sin(th))
        return a, n, B

    def wick_world(self):
        a, n, B = self.frame_vectors()
        return B[0] + a[0] * (self.Hc + 0.6), B[1] + a[1] * (self.Hc + 0.6)

    def wick_cell(self):
        x, y = self.wick_world()
        return x / self.asp, self.base_row - y

    def _emit(self, x, y, n, spread=1.0, up=14.0):
        if n <= 0:
            return
        s = np.stack([x + self.rng.normal(0, spread, n), y + self.rng.normal(0, 0.4, n),
                      self.rng.normal(0, 4, n) + self.lean * 5, -self.rng.uniform(up * 0.5, up, n),
                      self.rng.uniform(0.4, 1.3, n)], 1).astype(np.float32)
        self.sparks = np.concatenate([self.sparks, s])[-700:]

    def _puff(self, x, y, n):
        s = np.stack([x + self.rng.normal(0, 2, n), y + self.rng.normal(0, 0.5, n),
                      self.rng.normal(0, 1, n), np.ones(n)], 1).astype(np.float32)
        self.smoke = np.concatenate([self.smoke, s])[-400:]

    # ------------------------------------------------------------------ logic
    def update(self, dt, mouse, mouse_down=False):
        import pygame
        self.t += dt
        self.phase_t += dt
        mcx, mcy = mouse[0] / self.CELL_W, mouse[1] / self.CELL_H
        inside_win = 0 <= mcx < self.COLS and 0 <= mcy < self.ROWS
        speed_x = 0.0
        if self.last_mouse is not None and dt > 0:
            speed_x = (mcx - self.last_mouse[0]) / dt
        self.last_mouse = (mcx, mcy)

        # ---- огонь на курсоре
        holding = bool(mouse_down) and inside_win
        self.hand += ((1.0 if holding else 0.0) - self.hand) * (1 - math.exp(-dt * (14 if holding else 8)))
        self.hand_pos = (mcx, mcy)
        self.hand_lean += (float(np.clip(-speed_x * 0.012, -1.6, 1.6)) - self.hand_lean) * (1 - math.exp(-dt * 8))
        try:
            pygame.mouse.set_visible(not holding)
        except pygame.error:
            pass
        if self.hand > 0.3 and self.rng.random() < dt * 6:
            self._emit(mcx, mcy - 6, 1, 0.5, 8)

        # ---- поджиг: огонь курсора у фитиля
        wx, wy = self.wick_cell()
        d = math.hypot((mcx - wx) * self.asp, (mcy - 3) - wy)
        if self.phase == "idle" and self.hand > 0.5 and d < 4.5:
            self.touch += dt
            if self.touch > 0.25:
                self.ignite()
        else:
            self.touch = max(0.0, self.touch - dt)

        # ---- сквозняк от быстрого курсора рядом с пламенем
        near = math.exp(-(((mcx - wx) * self.asp) ** 2 + (mcy - wy + 8) ** 2) / 250.0)
        wind = float(np.clip(-speed_x * 0.01, -1.5, 1.5)) * near
        target_lean = wind + 0.08 * math.sin(self.t * 1.3) - self.omega * 0.5
        self.lean += (target_lean - self.lean) * (1 - math.exp(-dt * 6))

        p = self.phase
        if p == "idle":
            self.flame = 0.0
        elif p == "ignite":
            self.flame = smoothstep(0.0, 1.0, self.phase_t)
            if self.phase_t > 1.0:
                self.set_phase("burn")
        elif p == "burn":
            self.flame = 1.0
            if self.rng.random() < dt * 2:
                self._emit(wx, wy - 9, 1, 0.5, 8)
            if self.phase_t > BURN_TIME:
                self.set_phase("wobble")
        elif p == "wobble":
            k = smoothstep(0.0, WOBBLE_TIME, self.phase_t)
            self.theta = 0.035 * k * math.sin(self.phase_t * 16) * (1 - 0.5 * k) + 0.05 * k * k
            if self.phase_t > WOBBLE_TIME:
                self.omega = 0.6
                self.set_phase("fall")
        elif p == "fall":
            # перевёрнутый маятник вокруг нижнего угла
            L = math.hypot(self.Rw, self.Hc / 2)
            self.omega += (9.0 / L) * math.sin(self.theta + 0.2) * dt * 6
            self.theta += self.omega * dt
            if self.theta >= math.pi / 2:
                self.theta = math.pi / 2
                if abs(self.omega) > 0.4:
                    self.omega = -self.omega * 0.22          # отскок
                    wx2, wy2 = self.wick_cell()
                    self._emit(wx2, self.base_row - 1, 40, 4.0, 26)
                    if self.fire == 0:
                        self.fire_cx = (self.cx0 + self.wick_world()[0] / self.asp) / 2 + 4
                        self.fire = 0.25
                        self.spread = 6.0
                else:
                    self.omega = 0.0
                    self.set_phase("blaze")
        elif p == "blaze":
            self.fire = min(1.0, self.fire + dt * 0.5)
            full = max(self.fire_cx, self.COLS - self.fire_cx) + FIRE_EDGE   # до обоих краёв
            self.spread = min(full, self.spread + dt * (16 + 26 * self.fire))
            self.flame = max(0.0, self.flame - dt * 0.5)
            self.char = min(1.0, self.char + dt * 0.12)
            if self.phase_t > FIRE_TIME:
                self.set_phase("dying")
        elif p == "dying":
            self.fire = max(0.0, self.fire - dt * 0.28)
            self.char = min(1.0, self.char + dt * 0.1)
            if self.rng.random() < dt * 18 * (1 - self.fire):
                self._puff(self.fire_cx + self.rng.normal(0, self.spread * 0.4), self.base_row - 2, 1)
            if self.phase_t > 5.0:
                self.set_phase("reset")
        elif p == "reset":
            self.fade = smoothstep(0.0, 1.5, self.phase_t)
            if self.phase_t > 1.8:
                self.reset()
                self.fade_in = 0.0

        if self.flame_override is not None:
            self.flame = self.flame_override
        self.fade_in = min(1.0, self.fade_in + dt * 0.8)
        self._step_fire(dt)
        self._step_particles(dt)
        self.glitch = max(0.0, self.glitch - dt * 3)
        if p == "blaze" and self.rng.random() < dt * 0.25:
            self.glitch, self.glitch_seed = self.rng.uniform(0.2, 0.5), int(self.rng.integers(1 << 30))

        dens, color = self.render()
        return dict(dens=dens, color=color, glow=0.14, chroma=0.06 + 0.35 * self.glitch,
                    glitch=self.glitch, glitch_seed=self.glitch_seed + int(self.t * 20), dither=0.7)

    def _step_fire(self, dt):
        """«Doom fire» только над столом: тепло поднимается, остывает, колышется."""
        C = self.COLS
        top = self.base_row + 1
        heat = self.heat[:top]
        src = np.zeros(C, np.float32)
        if self.fire > 0:
            d = np.abs(np.arange(C) - self.fire_cx) / max(self.spread, 1.0)
            mound = smoothstep(1.0, 0.15, d)                   # в центре сильнее — костёр «холмиком»
            src = self.fire * (0.55 + 0.38 * mound) * (d < 1)
            src *= 0.75 + 0.35 * self.rng.random(C)
        for _ in range(2):
            heat[-1] = np.maximum(heat[-1] * 0.85, src)
            rnd = self.rng.random((top - 1, C), dtype=np.float32)
            drift = self.rng.integers(-1, 2, (top - 1, C))
            drift += ((rnd < 0.2 * abs(self.lean)) * int(np.sign(self.lean))).astype(drift.dtype)
            idx = np.clip(np.arange(C)[None, :] + drift, 0, C - 1)
            up = np.take_along_axis(heat[1:], idx, axis=1)
            heat[:-1] = np.maximum(up - rnd * self.decay, 0)  # быстрое остывание -> невысокий огонь
        self.heat[top:] = 0

    def _step_particles(self, dt):
        s = self.sparks
        if len(s):
            s[:, 0] += s[:, 2] * dt * self.asp
            s[:, 1] += s[:, 3] * dt
            s[:, 2] += self.lean * dt * 5 + self.rng.normal(0, 8, len(s)) * dt
            s[:, 3] += 7 * dt
            s[:, 4] -= dt
            self.sparks = s[s[:, 4] > 0]
        m = self.smoke
        if len(m):
            m[:, 0] += (m[:, 2] + np.sin(self.t * 2 + m[:, 1])) * dt * 2.5
            m[:, 1] -= dt * 5
            m[:, 3] -= dt * 0.3
            self.smoke = m[m[:, 3] > 0]

    # ------------------------------------------------------------------ render
    def flame_field(self, bx, by, H, Wd, lean, phase=0.0):
        """Пламя-капля с основанием в клетке (bx, by): -> (inside, hval, s, v)."""
        col, row, t = self.col, self.row, self.t
        s = (by - row) / max(H, 1e-3)
        sc = np.clip(s, 0, 1)
        turb = (sample(self.tex, col / 22 + phase, row / 10 + t * 1.9) - 0.5) * 2.2 * sc
        off = lean * H * 0.5 * sc ** 2 + turb
        dxf = (col - bx) * self.asp - off
        wf = Wd * np.clip(s + 0.14, 0, 1) ** 0.45 * np.clip(1 - s, 0, 1) ** 1.6 + 1e-3
        v = 1 - np.abs(dxf) / wf
        inside = (v > 0) & (s > -0.15) & (s < 1)
        hval = np.clip(v * 1.25, 0, 1) * (1 - 0.6 * sc) + 0.2 * (s < 0.45) * v
        return inside, hval, s, v

    def render(self):
        C, R = self.COLS, self.ROWS
        col, row, t = self.col, self.row, self.t
        fl = self.flame
        flick = 0.86 + 0.14 * math.sin(t * 17) * math.sin(t * 7.3)
        wx, wy = self.wick_cell()
        hx, hy = self.hand_pos

        # ---- карта света: пламя свечи, огонь курсора, костёр
        def point(px, py, k, rad):
            dx = (col - px) * self.asp
            dy = row - py
            return k * np.exp(-(dx * dx + dy * dy) / rad)

        light = point(wx + self.lean, wy - 6, fl * flick, 420.0)
        if self.hand > 0.01:
            light = light + point(hx, hy - 4, self.hand * 0.7 * flick, 160.0)
        if self.fire > 0 or self.heat.max() > 0.05:
            fl_map = blur(self.heat, 4)
            light = light + np.clip(fl_map * 2.2, 0, 1.2)
        light = np.clip(light, 0, 1.4)

        # ---- стена: почти чёрная, фактура проступает только у огня
        wall_n = sample(self.tex, col / 60, row / 30)
        grain = sample(self.tex_fine, col / 20, row / 9)
        dens = 0.13 * light * smoothstep(0.3, 0.8, wall_n * 0.4 + grain * 0.6)
        color = mix(rgb(20, 6, 4), rgb(170, 70, 28), np.clip(light, 0, 1))

        # ---- стол
        floor = row > self.base_row
        depth = (row - self.base_row) / (R - self.base_row)
        boards = 0.5 + 0.5 * np.sin(col * 0.09 + 3 * sample(self.tex, col / 80, depth))
        f_light = light * np.exp(-depth * 2.5)
        f_dens = (0.05 + 0.4 * f_light) * (0.6 + 0.4 * boards) * (1 - 0.5 * depth)
        dens = np.where(floor, f_dens, dens)
        color = np.where(floor[..., None], mix(rgb(24, 10, 6), rgb(200, 90, 35), np.clip(f_light, 0, 1)), color)
        edge = np.abs(row - self.base_row - 0.5) < 0.5
        dens = np.where(edge, np.maximum(dens, 0.10 + 0.4 * light), dens)

        # ---- свеча: объёмный цилиндр (бок, верхний эллипс с лужицей воска, потёки)
        a, n, B = self.frame_vectors()
        Xw = col * self.asp - B[0]
        Yw = (self.base_row - row + 0.5) - B[1]
        lx = Xw * n[0] + Yw * n[1]
        ly = Xw * a[0] + Yw * a[1]
        Rw, Hc, e = self.Rw, self.Hc, self.e
        nx = np.clip(lx / Rw, -1, 1)
        k = np.sqrt(np.clip(1 - nx * nx, 0, 1))
        in_x = np.abs(lx) <= Rw
        side = in_x & (ly >= -e * k) & (ly <= Hc - e * k)
        cap = in_x & (ly > Hc - e * k) & (ly <= Hc + e * k)
        # потёки воска от верхней кромки
        di = ((lx / Rw + 1) * 14).astype(np.int32).clip(0, 63)
        dl = np.where(self.drip_seed[di] > 0.55, 2 + 9 * self.drip_seed[(di * 7) % 64], 0)
        drip = in_x & (ly <= Hc - e * k) & (ly > Hc - e * k - dl)
        # контактная тень под свечой
        if self.theta < 0.2:
            sh = floor & (np.abs((col - self.cx0) * self.asp - Rw * 0.0 - 0.0) < Rw * 1.6) & (row < self.base_row + 3)
            dens = np.where(sh, dens * 0.3, dens)

        cand_lit = np.clip(fl * flick + 0.75 * light, 0, 1.3)
        lam = np.clip(-0.35 * nx + 0.94 * k, 0, 1)                  # ключевой свет слева-спереди
        rim = (1 - k) ** 3
        dist_top = np.clip(Hc - ly, 0, None)
        sss = np.exp(-dist_top / 5.5) * fl                          # воск просвечивает у пламени
        body_l = (0.05 + 0.55 * cand_lit * np.exp(-dist_top / 22)) * (0.35 + 0.65 * lam) \
            + 0.55 * sss * (0.5 + 0.5 * k) + 0.10 * rim * cand_lit
        body_l = body_l * (0.25 + 0.75 * k ** 0.7)               # цилиндр: края уходят в тень
        body_l = body_l + 0.12 * drip * cand_lit
        body_c = mix(WAX_DARK, WAX, np.clip(body_l * 1.1, 0, 1))
        body_c = mix(body_c, WAX_GLOW, np.clip(sss * 0.9 + rim * 0.3 * fl, 0, 1))
        body_c = mix(body_c, CHAR, self.char * 0.8)
        body_d = np.clip(0.10 + 0.80 * body_l, 0, 1) * (1 - 0.5 * self.char)

        # верх: эллипс, внутри — растопленная лужица, по краю — светлый бортик
        q = np.sqrt((lx / Rw) ** 2 + ((ly - Hc) / max(e, 1e-3)) ** 2)
        pool = q < 0.78
        cap_l = np.where(pool, 0.35 + 0.65 * fl * flick, 0.25 + 0.6 * cand_lit)
        cap_c = np.where(pool[..., None], mix(rgb(120, 60, 20), rgb(255, 190, 90), fl * flick + 0 * q),
                         mix(WAX_DARK, rgb(255, 200, 140), np.clip(cand_lit, 0, 1)))
        cap_c = mix(cap_c, CHAR, self.char * 0.8)

        cand = side | cap
        dens = np.where(cap, np.clip(0.15 + 0.75 * cap_l, 0, 1) * (1 - 0.5 * self.char), np.where(side, body_d, dens))
        color = np.where(cap[..., None], cap_c, np.where(side[..., None], body_c, color))

        # фитиль
        wick_l = (np.abs(lx) < 0.45) & (ly > Hc - 0.3) & (ly < Hc + 1.6)
        dens = np.where(wick_l, 0.55, dens)
        color = np.where(wick_l[..., None], rgb(30, 14, 10) + rgb(255, 120, 40) * fl, color)

        # ---- пламя свечи (всегда тянется вверх, при падении — «хвостом»)
        if fl > 0.01:
            Hf = 15 * fl * (0.92 + 0.08 * math.sin(t * 9) + 0.04 * math.sin(t * 23))
            ins, hv, s, v = self.flame_field(wx, wy - 0.6, Hf, 6.5 * fl, self.lean)
            fcol = fire_color(np.clip(hv * 1.02, 0, 1))
            fcol = mix(fcol, BLUE, smoothstep(0.22, -0.05, s) * smoothstep(0.55, 0.15, v) * 0.7)
            dens = np.where(ins, np.clip(0.40 + 0.6 * hv, 0, 1), dens)
            color = np.where(ins[..., None], fcol, color)

        # ---- костёр (поверх свечи там, где горячо)
        h = self.heat
        on = h > 0.05
        dens = np.where(on, np.maximum(dens * (1 - smoothstep(0.05, 0.3, h)), np.clip(h ** 0.9, 0, 1)), dens)
        color = np.where(on[..., None], fire_color(h), color)

        # ---- огонь на курсоре
        if self.hand > 0.02:
            ins, hv, s, v = self.flame_field(hx, hy, 11 * self.hand, 5.5 * self.hand, self.hand_lean, phase=0.5)
            fcol = fire_color(np.clip(hv, 0, 1))
            fcol = mix(fcol, BLUE, smoothstep(0.25, -0.05, s) * smoothstep(0.55, 0.15, v) * 0.6)
            dens = np.where(ins, np.clip(0.4 + 0.6 * hv, 0, 1), dens)
            color = np.where(ins[..., None], fcol, color)
            # подсказка: фитиль «тянется» к огню
            if self.phase == "idle":
                near = point(wx, wy, 1.0, 30.0) * self.hand
                glow_w = near > 0.25
                dens = np.where(glow_w, np.maximum(dens, 0.35 * near), dens)

        # ---- надпись из углей (если задана)
        if self.text_mask is not None and self.fire > 0.2:
            kx = smoothstep(0.2, 0.8, self.fire)
            fl_t = 0.6 + 0.4 * sample(self.tex, col / 14, row / 7 + t * 2.0)
            tm = self.text_mask * kx
            msk = tm > 0.45
            dens = np.where(msk, np.maximum(dens, 0.25 + 0.4 * tm * fl_t), dens)
            color = np.where(msk[..., None], fire_color(0.35 + 0.35 * tm * fl_t), color)

        # ---- искры и дым
        if len(self.sparks):
            sx = self.sparks[:, 0].astype(np.int32)
            sy = self.sparks[:, 1].astype(np.int32)
            ok = (sx >= 0) & (sx < C) & (sy >= 0) & (sy < R)
            life = np.clip(self.sparks[ok, 4], 0, 1)
            dens[sy[ok], sx[ok]] = np.maximum(dens[sy[ok], sx[ok]], 0.45 + 0.4 * life)
            color[sy[ok], sx[ok]] = fire_color(0.5 + 0.45 * life)
        if len(self.smoke):
            mx = self.smoke[:, 0].astype(np.int32)
            my = self.smoke[:, 1].astype(np.int32)
            ok = (mx >= 0) & (mx < C) & (my >= 0) & (my < R)
            dens[my[ok], mx[ok]] = np.maximum(dens[my[ok], mx[ok]], 0.28 * self.smoke[ok, 3])
            color[my[ok], mx[ok]] = SMOKE

        # виньетка — края всегда в темноте
        vig = 1 - 0.75 * smoothstep(0.35, 1.05, np.hypot((col / C - 0.5) * 1.6, (row / R - 0.62) * 1.5))
        vig = np.maximum(vig, 0.9 * smoothstep(0.05, 0.35, self.heat))     # огонь у краёв не гасим
        dens = dens * vig * (1 - self.fade) * self.fade_in
        return dens.astype(np.float32), color.astype(np.float32)

    # ------------------------------------------------------------------ hud
    def hud(self, fps, screen_pos):
        Y, X = "\x1b[33m", "\x1b[0m"
        tip = "hold LMB, bring fire to the wick" if self.phase == "idle" else ""
        return [
            f"{Y}[RENDER]{X} Ember Ramp / doom-fire  |  {fps:4.1f} FPS  |  phase={self.phase:<7} {tip}",
            f"{Y}[FLAME]{X}  candle={self.flame:.2f} hand={self.hand:.2f} lean={self.lean:+.2f}  |  "
            f"tilt={math.degrees(self.theta):5.1f}  fire={self.fire:.2f} spread={self.spread:4.1f}",
        ]


if __name__ == "__main__":
    run(EmberCandle(" ".join(sys.argv[1:])))

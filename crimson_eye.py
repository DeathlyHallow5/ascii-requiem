"""
crimson_eye.py — 3D spherical gothic crimson / bone / cyan ASCII eye.

Глаз из ~20 000 глифов: следит за курсором (саккады + микро-саккады),
моргает, сужает зрачок при «угрозе», радужка с радиальными волокнами,
которые сжимаются/растягиваются вместе со зрачком, хроматическая
аберрация по краям и глитч-полосы.

Установка:   pip install pygame numpy
Запуск:      python crimson_eye.py

Управление:
    мышь            — глаз смотрит на курсор (на Windows — даже за пределами окна)
    ЛКМ / Space     — моргнуть
    G               — глитч
    D               — резко расширить зрачок
    P / F12         — скриншот
    Esc             — выход
"""

import math

import numpy as np

from ascii_engine import make_fbm, mix, rgb, run, sample, smoothstep

# палитра «ксерокс-чернила»
BLACK = rgb(6, 2, 4)
BLOOD = rgb(46, 2, 9)
CRIMSON = rgb(168, 16, 32)
ROSE = rgb(160, 62, 70)
BONE = rgb(206, 192, 184)
CYAN = rgb(50, 170, 165)

# геометрия (нормализованные координаты: высота окна = 2.0)
EYE_A = 1.34        # полуширина разреза
UPPER_H = 0.80      # верхнее веко
LOWER_H = 0.70      # нижнее веко
BALL_R = 1.22       # радиус глазного яблока
IRIS_TH = 0.74      # угловой радиус радужки (рад) -> радужка почти во весь разрез
PUPIL_R = 0.36      # зрачок в долях радужки при pupil_scale = 1


class CrimsonEye:
    TITLE = "Eye - Crimson"
    COLS, ROWS = 224, 96
    CELL_W, CELL_H = 6, 10

    def __init__(self):
        self.banner = (f"[ENGINE] Eye - Crimson :: 3D Spherical Ink ASCII "
                       f"({self.COLS * self.ROWS:,} glyphs)")
        W, H = self.COLS * self.CELL_W, self.ROWS * self.CELL_H
        self.wpx, self.hpx = W, H
        half = H / 2
        px = (np.arange(self.COLS, dtype=np.float32) + 0.5) * self.CELL_W
        py = (np.arange(self.ROWS, dtype=np.float32) + 0.5) * self.CELL_H
        self.u = ((px - W / 2) / half)[None, :].repeat(self.ROWS, 0)
        self.v = ((py - H / 2) / half)[:, None].repeat(self.COLS, 1)

        self.tex = make_fbm(256, 5, 4, seed=7)
        self.tex_fine = make_fbm(256, 4, 16, seed=11)
        self.tex_fiber = make_fbm(256, 3, 48, seed=23)
        self.tex_streak = make_fbm(256, 4, 8, seed=31)
        rng = np.random.default_rng(3)
        self.grain = rng.random((self.ROWS, self.COLS), dtype=np.float32)
        self.specks = rng.random((self.ROWS, self.COLS)) > 0.998
        self.rng = np.random.default_rng()

        self.t = 0.0
        self.yaw = self.pitch = 0.0
        self.sacc = np.zeros(2)
        self.micro = np.zeros(2)
        self.next_micro = 0.0
        self.pupil_scale = 1.0
        self.dilate = 0.0
        self.threat = 0.0
        self.blink_t = None
        self.next_blink = 2.5
        self.glitch = 0.0
        self.glitch_seed = 0
        self.last_mouse = None
        self.lid = 0.8
        self.lid_mul = 1.0          # внешнее управление веками (для монтажа)

    def setup(self, renderer):
        self.ren = renderer

    # ------------------------------------------------------------------ input
    def on_key(self, key):
        import pygame
        if key == pygame.K_SPACE:
            self.trigger_blink()
        elif key == pygame.K_g:
            self.trigger_glitch(1.0)
        elif key == pygame.K_d:
            self.dilate = 1.0

    def on_click(self, mouse):
        self.trigger_blink()

    def trigger_blink(self):
        if self.blink_t is None:
            self.blink_t = 0.0

    def trigger_glitch(self, strength=1.0):
        self.glitch = max(self.glitch, strength)
        self.glitch_seed = int(self.rng.integers(1 << 30))

    # ------------------------------------------------------------------ logic
    def update(self, dt, mouse, mouse_down=False):
        self.t += dt
        mx, my = mouse
        cx, cy = self.wpx / 2, self.hpx / 2

        # взгляд: саккады, а не плавное «плавание»
        depth = self.hpx * 0.85
        target = np.array([np.clip(math.atan2(mx - cx, depth), -0.58, 0.58),
                           np.clip(math.atan2(my - cy, depth), -0.40, 0.40)])
        if np.abs(target - self.sacc).sum() > 0.03:
            self.sacc = target
        if self.t > self.next_micro:
            self.micro = self.rng.normal(0, 0.010, 2)
            self.next_micro = self.t + self.rng.uniform(0.2, 0.8)
        k = 1 - math.exp(-dt * 26)
        self.yaw += (self.sacc[0] + self.micro[0] - self.yaw) * k
        self.pitch += (self.sacc[1] + self.micro[1] - self.pitch) * k

        # угроза: быстрый курсор или курсор прямо у зрачка
        speed = 0.0
        if self.last_mouse is not None and dt > 0:
            speed = math.hypot(mx - self.last_mouse[0], my - self.last_mouse[1]) / dt
        self.last_mouse = (mx, my)
        dist = math.hypot(mx - cx, my - cy) / self.hpx
        tgt = min(1.0, min(1.0, speed / 3000) * 0.9 + max(0.0, 1 - dist / 0.16) * 0.8)
        rate = 6.0 if tgt > self.threat else 0.8
        self.threat += (tgt - self.threat) * (1 - math.exp(-dt * rate))

        # зрачок: «дыхание», сужение при угрозе, расширение по D
        self.dilate = max(0.0, self.dilate - dt * 0.6)
        p = 1.0 + 0.06 * math.sin(self.t * 0.9) + 0.03 * math.sin(self.t * 2.3)
        p += 0.85 * smoothstep(0.0, 0.3, self.dilate) - 0.55 * self.threat
        self.pupil_scale += (p - self.pupil_scale) * (1 - math.exp(-dt * 6))

        # моргание
        if self.t > self.next_blink:
            self.trigger_blink()
            self.next_blink = self.t + self.rng.uniform(2.5, 6.0)
            if self.rng.random() < 0.2:
                self.next_blink = self.t + 0.35
        b = 0.0
        if self.blink_t is not None:
            self.blink_t += dt
            bt = self.blink_t
            if bt < 0.07:
                b = bt / 0.07
            elif bt < 0.11:
                b = 1.0
            elif bt < 0.27:
                b = 1 - (bt - 0.11) / 0.16
            else:
                self.blink_t = None
        b = b * b * (3 - 2 * b)
        self.lid = float(np.clip((0.82 + 0.10 * self.threat) * (1 - b), 0.0, 0.92))

        if self.rng.random() < dt * (0.08 + 1.4 * self.threat ** 2):
            self.trigger_glitch(self.rng.uniform(0.4, 1.0))
        self.glitch = max(0.0, self.glitch - dt * 3.5)

        dens, color = self.render()
        return dict(dens=dens, color=color, glow=0.06,
                    chroma=0.40 + 0.35 * self.threat + 0.4 * self.glitch,
                    glitch=self.glitch, glitch_seed=self.glitch_seed + int(self.t * 24))

    # ------------------------------------------------------------------ render
    def render(self):
        u, v, t = self.u, self.v, self.t
        yaw, pitch, threat = self.yaw, self.pitch, self.threat

        # ===== веки =====
        uu = u / EYE_A
        base = np.clip(1 - uu * uu, 0, 1)
        up_shape = -UPPER_H * base ** 0.62 * (1 + 0.12 * uu) * (1 - 0.30 * pitch)
        lo_shape = LOWER_H * base ** 0.95 * (1 - 0.08 * uu) * (1 + 0.15 * pitch)
        lid_n = self.lid * self.lid_mul / 0.92
        closed = lo_shape * 0.72
        y_up = closed + (up_shape - closed) * lid_n
        y_lo = closed + (lo_shape - closed) * (0.25 + 0.75 * lid_n)
        inside = (v > y_up) & (v < y_lo) & (base > 0)
        d_up = v - y_up
        d_lo = y_lo - v

        # ===== глазное яблоко =====
        bx, by = u / BALL_R, (v - 0.03) / BALL_R
        r2 = bx * bx + by * by
        on_ball = r2 < 1
        nz = np.sqrt(np.clip(1 - r2, 0, 1))

        sy, cyw, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
        f = (sy * cp, sp, cyw * cp)
        e1 = (cyw, 0.0, -sy)
        e2 = (-sy * sp, cp, -cyw * sp)
        cos_th = bx * f[0] + by * f[1] + nz * f[2]
        th = np.arccos(np.clip(cos_th, -1, 1))
        a = bx * e1[0] + nz * e1[2]
        bb = bx * e2[0] + by * e2[1] + nz * e2[2]
        ang = np.arctan2(bb, a)
        ang_n = (ang / (2 * np.pi)) % 1.0
        r = th / IRIS_TH                        # 0 — центр зрачка, 1 — край радужки

        light = np.array([-0.45, -0.60, 0.66])
        light /= np.linalg.norm(light)
        lambert = np.clip(bx * light[0] + by * light[1] + nz * light[2], 0, 1)
        shade = (0.55 + 0.45 * lambert) * (0.50 + 0.50 * np.sqrt(nz))

        # --- склера: розовато-костяная, тёмная к краям, с кровавыми прожилками
        s_noise = sample(self.tex_fine, a * 0.6 + 0.3, bb * 0.6 + 0.7)
        vn = sample(self.tex, a * 0.8 + 0.11, bb * 0.8 + 0.37)
        vn2 = sample(self.tex_fine, a * 0.5 + 0.61, bb * 0.5 + 0.17)
        vein = np.maximum(smoothstep(0.92 - 0.06 * threat, 0.975, 1 - np.abs(2 * vn - 1)),
                          0.7 * smoothstep(0.94, 0.985, 1 - np.abs(2 * vn2 - 1)))
        vein *= smoothstep(1.0, 1.5, r)
        scl_col = mix(mix(ROSE, BONE, 0.30 + 0.45 * s_noise), CRIMSON, vein * 0.95)
        scl_den = (0.34 + 0.22 * s_noise) * (0.30 + 0.70 * shade)

        # --- радужка: волокна, которые «едут» вместе со зрачком
        rp = PUPIL_R * self.pupil_scale
        rw = np.clip((r - rp) / (1 - rp), 0, 1)
        fiber = sample(self.tex_fiber, ang_n * 3, rw * 0.10 + 0.05)
        streak = sample(self.tex_streak, ang_n * 5, rw * 0.22 + 0.4)
        crypt = smoothstep(0.70, 0.84, sample(self.tex_fine, ang_n * 4 + 0.3, rw * 0.35))
        red_amt = smoothstep(0.50 - 0.12 * threat, 0.64, streak * 0.45 + fiber * 0.55)
        red_amt = np.clip(red_amt + 0.5 * crypt * (rw > 0.25), 0, 1)
        # кольцо-«воротник» у зрачка и толстый лимб по краю
        collar = np.exp(-((rw - 0.06) / 0.035) ** 2)
        limbus = smoothstep(0.80, 0.90, r) * (1 - smoothstep(1.00, 1.06, r))
        iris_col = mix(BONE, ROSE, 0.10 + 0.25 * (1 - fiber))
        iris_col = mix(iris_col, CRIMSON, np.clip(red_amt + 0.7 * collar + 0.95 * limbus, 0, 1))
        iris_den = (0.56 + 0.30 * fiber) * (0.55 + 0.45 * shade)
        iris_den = np.maximum(iris_den, 0.92 * limbus) + 0.10 * collar

        # --- зрачок (край слегка «живой»)
        wob = (sample(self.tex_fine, ang_n * 3, t * 0.05) - 0.5) * 0.05
        pupil = 1 - smoothstep(rp - 0.025, rp + 0.025, r + wob)
        pupil_rim = np.exp(-((r - rp) / 0.05) ** 2)

        # блики на роговице, привязаны к зрачку
        pcx, pcy = BALL_R * f[0], BALL_R * f[1] + 0.03
        prad = BALL_R * math.sin(IRIS_TH * rp)
        d1 = np.hypot(u - (pcx - 0.25 * prad), v - (pcy - 0.30 * prad))
        d2 = np.hypot(u - (pcx + 0.35 * prad), v - (pcy + 0.45 * prad))
        glint = np.maximum(1 - smoothstep(0.035, 0.08, d1), 0.7 * (1 - smoothstep(0.015, 0.04, d2)))

        in_iris = r < 1.02
        groove = np.exp(-((r - 1.07) / 0.05) ** 2)          # тень сразу за лимбом
        ball_col = np.where(in_iris[..., None], iris_col, scl_col)
        ball_den = np.where(in_iris, iris_den, scl_den * (1 - 0.75 * groove))
        ball_col = mix(ball_col, BLOOD * 0.6, pupil)
        ball_den = ball_den * (1 - pupil) + 0.10 * pupil + 0.18 * pupil_rim * (1 - pupil)
        ball_col = mix(ball_col, BONE, glint)
        ball_den = np.maximum(ball_den, glint)

        # тень от век
        lid_sh = (0.15 + 0.85 * smoothstep(0.0, 0.26, d_up)) * (0.45 + 0.55 * smoothstep(0.0, 0.12, d_lo))
        ball_den = ball_den * lid_sh
        ball_col = mix(BLOOD, ball_col, 0.35 + 0.65 * lid_sh)

        corner = 0.25 + 0.2 * sample(self.tex_fine, u * 0.8, v * 0.8)
        eye_den = np.where(on_ball, ball_den, corner * smoothstep(0, 0.2, d_up))
        eye_col = np.where(on_ball[..., None], ball_col, CRIMSON * 0.8)

        # ресничный край и влажная кромка нижнего века
        eye_den *= smoothstep(0.0, 0.03, d_up)
        rim = (d_lo < 0.03) & inside
        eye_den = np.where(rim, 0.45, eye_den)
        eye_col = np.where(rim[..., None], CRIMSON, eye_col)

        # ===== кожа вокруг: тёмные складки + «ксерокс»-пятна костяного цвета =====
        q = np.sqrt((u / EYE_A) ** 2 + (v / 0.9) ** 2)
        warp = sample(self.tex, u * 0.35 + 0.5, v * 0.35 + t * 0.004)
        folds = 0.5 + 0.5 * np.sin(q * 22 - warp * 8)
        big = sample(self.tex, u * 0.40 + yaw * 0.03 + 0.21, v * 0.40 + pitch * 0.03 + 0.63)
        fine = sample(self.tex_fine, u * 0.9, v * 0.9)
        # горизонтальные мазки — как растянутые строки в референсе
        smear = sample(self.tex_fine, u * 0.08 + 0.4, v * 2.2 + 0.1)
        hatch = 0.5 + 0.5 * np.sin(u * 34 + v * 10 + fine * 7)
        skin_den = 0.03 + 0.22 * big * big * (0.30 + 0.70 * folds) * (0.6 + 0.4 * hatch)
        patch = smoothstep(0.71, 0.79, big * 0.55 + fine * 0.25 + smear * 0.3)
        stip = (fine * 0.45 + self.grain * 0.55) > 0.48
        white_amt = patch * stip
        skin_col = mix(mix(BLOOD, CRIMSON, 0.25 + 0.55 * folds * big), BONE, white_amt * (0.75 + 0.25 * fine))
        skin_den = np.where(white_amt > 0.5, 0.28 + 0.25 * fine, skin_den)

        crease = np.exp(-((v - (up_shape - 0.22)) / 0.05) ** 2) * base
        under = np.exp(-((v - (lo_shape + 0.16)) / 0.06) ** 2) * base
        dist_out = np.where(v < y_up, y_up - v, v - y_lo)
        around = smoothstep(0.0, 0.18, np.minimum(dist_out, 9))
        skin_den = skin_den * (0.12 + 0.88 * around) * (1 - 0.8 * crease) * (1 - 0.5 * under)

        dens = np.where(inside, eye_den, skin_den)
        col = np.where(inside[..., None], eye_col, skin_col)

        # виньетка, «дрожание чернил», бирюзовые крапинки
        vig = 1 - 0.80 * smoothstep(0.55, 1.6, np.hypot(u * 0.75, v))
        dens = dens * vig + (self.rng.random(dens.shape, dtype=np.float32) - 0.5) * 0.04
        dens = np.clip(dens * (1 + 0.15 * threat), 0, 1)
        col = np.where(self.specks[..., None], CYAN, col)
        dens = np.where(self.specks, np.maximum(dens, 0.5), dens)
        return dens.astype(np.float32), col.astype(np.float32)

    # ------------------------------------------------------------------ hud
    def hud(self, fps, screen_pos):
        R, X = "\x1b[31m", "\x1b[0m"
        od = f" {R}[OVERDRIVE]{X}" if self.threat > 0.55 else ""
        return [
            f"{R}[RENDER]{X} Gothic 3-Tone Xerox Ramp + Chroma Bleed  |  {fps:4.1f} FPS",
            f"{R}[TRACK]{X}  x={screen_pos[0]:04d} y={screen_pos[1]:04d}  |  "
            f"yaw={self.yaw:+.2f} pitch={self.pitch:+.2f}  |  pupil={self.pupil_scale:.2f}{od}",
        ]


if __name__ == "__main__":
    run(CrimsonEye())

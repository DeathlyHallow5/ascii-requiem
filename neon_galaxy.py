"""
neon_galaxy.py — неоновая спиральная галактика из ASCII-символов.

~26 000 звёзд в 3D: логарифмические спиральные рукава, тёплое ядро,
пылевые полосы, дифференциальное вращение (внутри быстрее, снаружи медленнее).
На старте галактика «рисуется» — звёзды появляются от центра к краю,
как будто их кто-то выводит пером.

Установка:   pip install pygame numpy
Запуск:      python neon_galaxy.py

Управление:
    мышь (Y)        — наклон диска
    мышь (X)        — поворот камеры
    ЛКМ (держать)   — гравитационный «толчок» к курсору
    R               — нарисовать заново
    C               — сменить палитру (neon / ember / ice)
    G               — глитч
    P / F12         — скриншот
    Esc             — выход
"""

import math

import numpy as np

from ascii_engine import blur, rgb, run, smoothstep

PALETTES = {
    "neon": dict(core=rgb(255, 236, 190), inner=rgb(255, 150, 80), arm=rgb(255, 60, 170),
                 outer=rgb(130, 70, 255), dust=rgb(40, 140, 255), bg=rgb(8, 4, 22)),
    "ember": dict(core=rgb(255, 245, 210), inner=rgb(255, 170, 60), arm=rgb(235, 60, 30),
                  outer=rgb(150, 20, 40), dust=rgb(255, 120, 40), bg=rgb(14, 3, 3)),
    "ice": dict(core=rgb(240, 255, 255), inner=rgb(150, 240, 255), arm=rgb(60, 170, 255),
                outer=rgb(90, 80, 255), dust=rgb(200, 120, 255), bg=rgb(2, 6, 18)),
}
ARMS = 2
N_STARS = 26000
N_BG = 900


class NeonGalaxy:
    TITLE = "Galaxy - Neon"
    COLS, ROWS = 224, 96
    CELL_W, CELL_H = 6, 10
    RAMP = " .`'-,:;~^+*=!ilxzcoaensXKAHN#%&@"

    def __init__(self):
        self.banner = f"[ENGINE] Galaxy - Neon :: {N_STARS:,} stars -> {self.COLS * self.ROWS:,} glyphs"
        self.rng = np.random.default_rng(42)
        self.pal_names = list(PALETTES)
        self.pal_i = 0
        self._make_stars()
        self.bg_x = self.rng.random(N_BG) * self.COLS
        self.bg_y = self.rng.random(N_BG) * self.ROWS
        self.bg_ph = self.rng.random(N_BG) * 6.28
        self.bg_sp = self.rng.uniform(0.5, 3.0, N_BG)

        self.t = 0.0
        self.draw_t = 0.0
        self.tilt = 1.05
        self.cam = 0.0
        self.pull = np.zeros(2)
        self.pull_amt = 0.0
        self.glitch = 0.0
        self.glitch_seed = 0

    def setup(self, renderer):
        self.ren = renderer

    def _make_stars(self):
        rng = self.rng
        n_core = N_STARS // 6
        n_arm = N_STARS - n_core
        # рукава: логарифмическая спираль + разброс, который растёт к краю
        r_arm = rng.gamma(2.0, 0.22, n_arm).clip(0.06, 1.6)
        arm = rng.integers(0, ARMS, n_arm)
        twist = 2.6
        th = arm * (2 * np.pi / ARMS) + np.log(r_arm + 0.05) * twist + rng.normal(0, 0.16 + 0.08 * r_arm, n_arm)
        # ядро: плотный эллипсоид
        r_core = np.abs(rng.normal(0, 0.09, n_core))
        th_core = rng.random(n_core) * 2 * np.pi
        self.r = np.concatenate([r_arm, r_core]).astype(np.float32)
        self.th0 = np.concatenate([th, th_core]).astype(np.float32)
        h = rng.normal(0, 1, N_STARS) * (0.025 + 0.07 * np.exp(-self.r * 6))
        self.h = h.astype(np.float32)
        self.is_core = np.concatenate([np.zeros(n_arm, bool), np.ones(n_core, bool)])
        self.mag = rng.random(N_STARS).astype(np.float32) ** 3      # редкие яркие звёзды
        self.tw = rng.random(N_STARS).astype(np.float32) * 6.28
        # пылевые полосы: звёзды на внутренней кромке рукава гаснут
        arm_phase = (th - np.log(r_arm + 0.05) * twist) % (2 * np.pi / ARMS)
        dust = np.zeros(N_STARS, np.float32)
        dust[:n_arm] = np.exp(-((arm_phase - 0.35) / 0.12) ** 2) * (r_arm > 0.18)
        self.dust = dust
        # порядок «рисования»: от центра к краю + чуть шума
        self.order = (self.r / 1.6 + rng.random(N_STARS) * 0.08).astype(np.float32)

    # ------------------------------------------------------------------ input
    def on_key(self, key):
        import pygame
        if key == pygame.K_r:
            self.draw_t = 0.0
        elif key == pygame.K_c:
            self.pal_i = (self.pal_i + 1) % len(self.pal_names)
            self.glitch, self.glitch_seed = 0.8, int(self.rng.integers(1 << 30))
        elif key == pygame.K_g:
            self.glitch, self.glitch_seed = 1.0, int(self.rng.integers(1 << 30))

    def on_click(self, mouse):
        pass

    # ------------------------------------------------------------------ logic
    def update(self, dt, mouse, mouse_down=False):
        self.t += dt
        self.draw_t += dt
        W, H = self.COLS * self.CELL_W, self.ROWS * self.CELL_H
        mx = float(np.clip(mouse[0] / W, 0, 1))
        my = float(np.clip(mouse[1] / H, 0, 1))
        k = 1 - math.exp(-dt * 3)
        self.tilt += ((0.35 + 0.95 * my) - self.tilt) * k
        self.cam += ((mx - 0.5) * 1.6 - self.cam) * k
        self.pull_amt += ((1.0 if mouse_down else 0.0) - self.pull_amt) * (1 - math.exp(-dt * 5))
        self.pull = np.array([(mx - 0.5) * 2 * W / H, (my - 0.5) * 2])
        self.glitch = max(0.0, self.glitch - dt * 2.5)
        dens, color = self.render()
        return dict(dens=dens, color=color, glow=0.22, chroma=0.18 + 0.5 * self.glitch,
                    glitch=self.glitch, glitch_seed=self.glitch_seed + int(self.t * 20), dither=0.9)

    # ------------------------------------------------------------------ render
    def render(self):
        P = PALETTES[self.pal_names[self.pal_i]]
        C, R = self.COLS, self.ROWS
        t = self.t

        # дифференциальное вращение
        omega = 0.55 / (self.r + 0.25) ** 0.8
        th = self.th0 + omega * t * 0.35 + self.cam
        x = self.r * np.cos(th)
        z = self.r * np.sin(th)
        y = self.h
        # наклон диска к зрителю
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        y2 = y * ct - z * st
        z2 = y * st + z * ct
        persp = 4.5 / (4.5 + z2)
        sx = x * persp
        sy = y2 * persp

        # «прорисовка» от центра наружу
        reveal = smoothstep(0.0, 0.05, self.draw_t * 0.22 - self.order)

        # притяжение к курсору
        if self.pull_amt > 0.01:
            dx = self.pull[0] - sx
            dy = self.pull[1] - sy
            d = np.sqrt(dx * dx + dy * dy) + 0.15
            f = self.pull_amt * 0.12 / d
            sx = sx + dx * np.minimum(f, 0.8)
            sy = sy + dy * np.minimum(f, 0.8)

        scale = R * 0.46
        cy = (sy * scale + R / 2).astype(np.int32)
        # клетки вытянуты по вертикали -> по X растягиваем
        cx = (sx * scale * (self.CELL_H / self.CELL_W) + C / 2).astype(np.int32)
        ok = (cx >= 0) & (cx < C) & (cy >= 0) & (cy < R) & (reveal > 0.01)

        # цвет звезды по радиусу
        rr = self.r
        c_in = smoothstep(0.0, 0.35, rr)[:, None]
        c_out = smoothstep(0.35, 1.2, rr)[:, None]
        col = P["core"] * (1 - c_in) + P["inner"] * c_in
        col = col * (1 - c_out) + (P["arm"] * (1 - c_out) + P["outer"] * c_out) * c_out
        col = np.where((self.mag > 0.6)[:, None], P["core"] * 0.6 + col * 0.4, col)
        col = col * (1 - 0.5 * self.dust[:, None]) + P["dust"] * 0.5 * self.dust[:, None]

        tw = 0.75 + 0.25 * np.sin(t * 3 + self.tw)
        w = (0.35 + 1.6 * self.mag) * tw * reveal * (1 - 0.75 * self.dust) * np.clip(persp, 0.6, 1.4)
        w = np.where(self.is_core, w * 0.8, w)

        flat = cy[ok] * C + cx[ok]
        ww = w[ok]
        acc = np.bincount(flat, ww, R * C).reshape(R, C)
        acc_c = np.stack([np.bincount(flat, ww * col[ok, i], R * C) for i in range(3)], -1).reshape(R, C, 3)
        color = acc_c / np.maximum(acc, 1e-6)[..., None]

        # свечение ядра и туманность вокруг рукавов
        neb = blur(acc_c, 3)
        lum = 1 - np.exp(-acc * 0.45)
        neb_l = neb.max(axis=2)
        dens = np.maximum(lum, smoothstep(0.02, 0.6, neb_l) * 0.45)
        color = np.where((acc > 0.05)[..., None], color, neb / np.maximum(neb_l, 1e-6)[..., None] * 0.85)
        color = color * (0.55 + 0.45 * np.clip(lum + neb_l, 0, 1))[..., None]

        # фоновые звёзды (мерцают)
        bx = self.bg_x.astype(np.int32)
        by = self.bg_y.astype(np.int32)
        bt = 0.5 + 0.5 * np.sin(t * self.bg_sp + self.bg_ph)
        bg_d = np.zeros((R, C), np.float32)
        np.maximum.at(bg_d, (by, bx), bt * 0.55)
        show_bg = bg_d > dens
        dens = np.where(show_bg, bg_d, dens)
        color = np.where(show_bg[..., None], np.array([0.75, 0.8, 1.0], np.float32), color)

        # еле заметный фон, чтобы глифы-«пыль» были и в пустоте
        dens = np.maximum(dens, 0.0)
        color = np.where((dens < 0.03)[..., None], P["bg"], color)
        return dens.astype(np.float32), color.astype(np.float32)

    # ------------------------------------------------------------------ hud
    def hud(self, fps, screen_pos):
        M, X = "\x1b[35m", "\x1b[0m"
        prog = min(1.0, self.draw_t * 0.22 / 1.1)
        return [
            f"{M}[RENDER]{X} Neon Spiral / {self.pal_names[self.pal_i]}  |  {fps:4.1f} FPS  |  "
            f"draw {prog * 100:5.1f}%",
            f"{M}[ORBIT]{X}  tilt={self.tilt:.2f} cam={self.cam:+.2f}  |  gravity={self.pull_amt:.2f}",
        ]


if __name__ == "__main__":
    run(NeonGalaxy())

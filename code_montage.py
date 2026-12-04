"""
code_montage.py — «art made with code ~»: нарезка коротких ASCII-работ
с глитч-склейками, в духе быстрых breakcore-монтажей.

Сцены:
    1  TORUS    — тор из точек, крутится, z-буфер + освещение
    2  WAVES    — золотые ленты-волны
    3  GLOBE    — оранжевая каркасная сфера
    4  RAIN     — серый дождь из символов
    5  NEBULA   — неоновая туманность с искривлением пространства
    6  TITLE    — крупный глитч-текст

Установка:   pip install pygame numpy
Запуск:      python code_montage.py
             python code_montage.py "свой текст для титра"

Управление:
    мышь            — влияет на каждую сцену (поворот / волна / ветер / вихрь)
    ← / →           — предыдущая / следующая сцена
    1..6            — сразу к сцене
    Space           — пауза автосмены (по умолчанию смена каждые ~2.8 с)
    G               — глитч
    P / F12         — скриншот
    Esc             — выход
"""

import math
import sys

import numpy as np

from ascii_engine import make_fbm, mix, rgb, run, sample, smoothstep

CUT_EVERY = 2.8


class CodeMontage:
    TITLE = "Montage - art made with code"
    COLS, ROWS = 224, 96
    CELL_W, CELL_H = 6, 10
    RAMP = " .`'-,:;~^+*=!|/ilrxzcoaensvuXKAHN#%&@"
    SCENES = ["TORUS", "WAVES", "GLOBE", "RAIN", "NEBULA", "TITLE"]

    def __init__(self, caption="art made with code ~"):
        self.caption = caption
        self.banner = f"[ENGINE] {self.TITLE} :: {len(self.SCENES)} pieces ({self.COLS * self.ROWS:,} glyphs)"
        C, R = self.COLS, self.ROWS
        self.asp = self.CELL_W / self.CELL_H
        self.col = np.arange(C, dtype=np.float32)[None, :].repeat(R, 0)
        self.row = np.arange(R, dtype=np.float32)[:, None].repeat(C, 1)
        # нормализованные координаты с учётом формы клетки (высота окна = 2)
        self.x = (self.col + 0.5 - C / 2) * self.asp / (R / 2)
        self.y = (self.row + 0.5 - R / 2) / (R / 2)
        self.tex = make_fbm(256, 5, 4, seed=13)
        self.tex2 = make_fbm(256, 4, 8, seed=17)
        self.rng = np.random.default_rng(7)

        # тор: сетка параметров
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 260, endpoint=False),
                           np.linspace(0, 2 * np.pi, 90, endpoint=False))
        self.tor_u, self.tor_v = u.ravel().astype(np.float32), v.ravel().astype(np.float32)
        # глобус: параллели и меридианы
        lat = np.concatenate([np.full(420, la) for la in np.linspace(-1.35, 1.35, 13)])
        lon = np.concatenate([np.linspace(0, 2 * np.pi, 420, endpoint=False)] * 13)
        mlon = np.concatenate([np.full(220, lo) for lo in np.linspace(0, 2 * np.pi, 18, endpoint=False)])
        mlat = np.concatenate([np.linspace(-np.pi / 2, np.pi / 2, 220)] * 18)
        self.g_lat = np.concatenate([lat, mlat]).astype(np.float32)
        self.g_lon = np.concatenate([lon, mlon]).astype(np.float32)
        # дождь
        self.r_head = self.rng.random(C).astype(np.float32) * R
        self.r_speed = self.rng.uniform(12, 45, C).astype(np.float32)
        self.r_len = self.rng.uniform(8, 30, C).astype(np.float32)
        # звёзды для туманности
        self.stars = self.rng.random((R, C)) > 0.992

        self.t = 0.0
        self.scene = 0
        self.scene_t = 0.0
        self.auto = True
        self.glitch = 0.0
        self.glitch_seed = 0
        self.mx = self.my = 0.0

    def setup(self, renderer):
        self.ren = renderer
        self.text_mask = self._text(self.caption, 120, 0.48)

    def _text(self, s, size, y_frac):
        import pygame
        C, R = self.COLS, self.ROWS
        font = None
        for name in ("impact", "arialblack", "consolas", "dejavusans"):
            p = pygame.font.match_font(name, bold=True)
            if p:
                font = pygame.font.Font(p, size)
                break
        font = font or pygame.font.Font(None, size + 6)
        # по буквам, с разрядкой — иначе в клетках буквы слипаются
        parts = [font.render(ch, True, (255, 255, 255)) for ch in s]
        gap = int(size * 0.22)
        surf = pygame.Surface((sum(p.get_width() + gap for p in parts), max(p.get_height() for p in parts)),
                              pygame.SRCALPHA)
        x = 0
        for p in parts:
            surf.blit(p, (x, 0))
            x += p.get_width() + gap
        w = int(surf.get_width() / self.asp * 0.9)
        h = surf.get_height()
        target = C * 0.86
        k = target / w
        w, h = int(w * k), max(4, int(h * k * 1.6))      # чуть вытянуть по вертикали
        surf = pygame.transform.smoothscale(surf, (w, h))
        a = pygame.surfarray.array_alpha(surf).T.astype(np.float32) / 255
        m = np.zeros((R, C), np.float32)
        y0, x0 = int(R * y_frac - h / 2), (C - w) // 2
        m[y0:y0 + h, x0:x0 + w] = a
        return m

    # ------------------------------------------------------------------ input
    def cut(self, idx):
        self.scene = idx % len(self.SCENES)
        self.scene_t = 0.0
        self.glitch = 1.0
        self.glitch_seed = int(self.rng.integers(1 << 30))

    def on_key(self, key):
        import pygame
        if key == pygame.K_RIGHT:
            self.cut(self.scene + 1)
        elif key == pygame.K_LEFT:
            self.cut(self.scene - 1)
        elif pygame.K_1 <= key <= pygame.K_6:
            self.cut(key - pygame.K_1)
        elif key == pygame.K_SPACE:
            self.auto = not self.auto
        elif key == pygame.K_g:
            self.glitch, self.glitch_seed = 1.0, int(self.rng.integers(1 << 30))

    def on_click(self, mouse):
        self.cut(self.scene + 1)

    # ------------------------------------------------------------------ logic
    def update(self, dt, mouse, mouse_down=False):
        self.t += dt
        self.scene_t += dt
        W, H = self.COLS * self.CELL_W, self.ROWS * self.CELL_H
        tx = float(np.clip(mouse[0] / W, 0, 1)) * 2 - 1
        ty = float(np.clip(mouse[1] / H, 0, 1)) * 2 - 1
        k = 1 - math.exp(-dt * 4)
        self.mx += (tx - self.mx) * k
        self.my += (ty - self.my) * k
        if self.auto and self.scene_t > CUT_EVERY:
            self.cut(self.scene + 1)
        self.glitch = max(0.0, self.glitch - dt * 4.5)
        if self.rng.random() < dt * 0.4:
            self.glitch, self.glitch_seed = max(self.glitch, 0.35), int(self.rng.integers(1 << 30))

        name = self.SCENES[self.scene]
        dens, color = getattr(self, "r_" + name.lower())(dt)
        # вспышка на склейке
        flash = smoothstep(0.12, 0.0, self.scene_t)
        dens = np.clip(dens + flash * 0.25 * (self.rng.random(dens.shape) > 0.6), 0, 1)
        glow = {"NEBULA": 0.20, "GLOBE": 0.18, "WAVES": 0.16}.get(name, 0.12)
        return dict(dens=dens, color=color, glow=glow, chroma=0.15 + 0.6 * self.glitch,
                    glitch=self.glitch, glitch_seed=self.glitch_seed + int(self.t * 30), dither=0.8)

    # ------------------------------------------------------------------ scenes
    def _splat(self, px, py, val, col_arr, depth):
        """Точки -> сетка с z-буфером (ближние пишутся последними)."""
        C, R = self.COLS, self.ROWS
        cx = (px * (R / 2) / self.asp + C / 2).astype(np.int32)
        cy = (py * (R / 2) + R / 2).astype(np.int32)
        ok = (cx >= 0) & (cx < C) & (cy >= 0) & (cy < R)
        order = np.argsort(-depth[ok])                      # дальние сначала
        cx, cy = cx[ok][order], cy[ok][order]
        dens = np.zeros((R, C), np.float32)
        color = np.zeros((R, C, 3), np.float32)
        dens[cy, cx] = val[ok][order]
        color[cy, cx] = col_arr[ok][order] if col_arr.ndim == 2 else col_arr
        return dens, color

    def r_torus(self, dt):
        t = self.t
        u, v = self.tor_u, self.tor_v
        Rr, rr = 0.95, 0.42
        x = (Rr + rr * np.cos(v)) * np.cos(u)
        y = (Rr + rr * np.cos(v)) * np.sin(u)
        z = rr * np.sin(v)
        nx, ny, nz = np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)
        A = t * 0.9 + self.mx * 1.5
        B = t * 0.55 + self.my * 1.2 + 0.9
        ca, sa, cb, sb = math.cos(A), math.sin(A), math.cos(B), math.sin(B)

        def rot(px, py, pz):
            py, pz = py * ca - pz * sa, py * sa + pz * ca
            px, py = px * cb - py * sb, px * sb + py * cb
            return px, py, pz
        x, y, z = rot(x, y, z)
        nx, ny, nz = rot(nx, ny, nz)
        persp = 3.2 / (3.2 + z)
        L = np.clip(nx * -0.4 + ny * -0.5 + nz * -0.77, 0, 1)
        val = 0.12 + 0.88 * L ** 0.9
        bone = np.array([0.92, 0.90, 0.88], np.float32)
        cool = np.array([0.30, 0.34, 0.42], np.float32)
        col = cool * (1 - L[:, None]) + bone * L[:, None]
        dens, color = self._splat(x * persp * 0.62, y * persp * 0.62, val, col, z)
        bg = (self.rng.random(dens.shape) > 0.985) * 0.12
        dens = np.maximum(dens, bg)
        color = np.where(((dens == bg) & (bg > 0))[..., None], np.array([0.3, 0.3, 0.35], np.float32), color)
        return dens, color

    def r_waves(self, dt):
        x, y, t = self.x, self.y, self.t
        dens = np.zeros_like(x)
        color = np.zeros(x.shape + (3,), np.float32)
        gold = rgb(255, 190, 70)
        deep = rgb(120, 55, 10)
        for k in range(9):
            ph = k * 0.7 + t * (0.9 + 0.07 * k)
            amp = 0.18 + 0.05 * math.sin(k * 1.3 + t * 0.5) + 0.08 * self.my
            yk = -0.95 + k * 0.24 + amp * np.sin(x * (2.2 + 0.15 * k) + ph) \
                + 0.06 * np.sin(x * 7 + ph * 1.7)
            slope = np.cos(x * (2.2 + 0.15 * k) + ph)              # «поворот» ленты
            thick = 0.035 + 0.05 * np.abs(slope)
            d = np.abs(y - yk) / thick
            band = np.clip(1 - d, 0, 1)
            shade = 0.35 + 0.65 * (0.5 + 0.5 * slope)
            stripe = 0.6 + 0.4 * np.sin((x * 40 + y * 12) - t * 6 + k)
            v = band * shade * stripe
            upd = v > dens
            dens = np.where(upd, v, dens)
            color = np.where(upd[..., None], mix(deep, gold, np.clip(shade, 0, 1)), color)
        return np.clip(dens * 1.15, 0, 1), color

    def r_globe(self, dt):
        t = self.t
        lat, lon = self.g_lat, self.g_lon + t * 0.6 + self.mx * 1.5
        x = np.cos(lat) * np.sin(lon)
        y = np.sin(lat)
        z = np.cos(lat) * np.cos(lon)
        tilt = 0.35 + self.my * 0.5
        ct, st = math.cos(tilt), math.sin(tilt)
        y, z = y * ct - z * st, y * st + z * ct
        pulse = 1 + 0.03 * math.sin(t * 5)
        front = -z
        val = np.where(front > 0, 0.55 + 0.45 * front, 0.12 + 0.12 * (1 + front))
        orange = rgb(255, 120, 30)
        ember = rgb(110, 30, 8)
        col = ember * (1 - np.clip(front, 0, 1)[:, None]) + orange * np.clip(front, 0, 1)[:, None]
        dens, color = self._splat(x * 0.82 * pulse, y * 0.82 * pulse, val, col, z)
        # орбитальное кольцо точек
        a = np.linspace(0, 2 * np.pi, 700, endpoint=False) + t * 1.4
        rx, ry, rz = 1.25 * np.cos(a), 0.0 * a, 1.25 * np.sin(a)
        ry, rz = ry * ct - rz * st, ry * st + rz * ct
        rd, rc = self._splat(rx, ry, np.full(700, 0.5, np.float32), rgb(255, 200, 120), rz)
        m = rd > dens
        dens = np.where(m, rd, dens)
        color = np.where(m[..., None], rc, color)
        return dens, color

    def r_rain(self, dt):
        C, R = self.COLS, self.ROWS
        wind = self.mx * 0.6
        self.r_head += self.r_speed * dt * (1 + 0.5 * abs(self.my))
        reset = self.r_head - self.r_len > R
        self.r_head[reset] = -self.rng.random(reset.sum()) * 20
        dist = self.r_head[None, :] - self.row                    # 0 — «голова» капли
        trail = np.clip(1 - dist / self.r_len[None, :], 0, 1) * (dist >= 0)
        head = (dist >= 0) & (dist < 1.2)
        shift = (wind * self.row).astype(np.int32)
        trail = np.take_along_axis(trail, (np.arange(C)[None, :] - shift) % C, axis=1)
        head = np.take_along_axis(head, (np.arange(C)[None, :] - shift) % C, axis=1)
        flick = sample(self.tex2, self.col / 3 + self.t * 2, self.row / 2)
        dens = trail ** 1.4 * (0.5 + 0.5 * flick)
        dens = np.where(head, 0.95, dens)
        grey = np.array([0.62, 0.64, 0.68], np.float32)
        color = np.where(head[..., None], np.array([0.95, 0.97, 1.0], np.float32),
                         grey * (0.4 + 0.6 * trail[..., None]))
        return dens.astype(np.float32), color.astype(np.float32)

    def r_nebula(self, dt):
        x, y, t = self.x, self.y, self.t
        # вихрь вокруг курсора
        cx, cy = self.mx * 1.6, self.my
        dx, dy = x - cx, y - cy
        r = np.sqrt(dx * dx + dy * dy) + 1e-3
        swirl = 0.9 * np.exp(-r * 1.6)
        ang = np.arctan2(dy, dx) + swirl + t * 0.05
        xs, ys = cx + r * np.cos(ang), cy + r * np.sin(ang)
        w1 = sample(self.tex, xs * 0.25 + t * 0.01, ys * 0.25)
        w2 = sample(self.tex2, xs * 0.35 - t * 0.012, ys * 0.35 + 0.3)
        n = sample(self.tex, xs * 0.3 + w1 * 0.6, ys * 0.3 + w2 * 0.6 + t * 0.008)
        n2 = sample(self.tex2, xs * 0.6 + w2, ys * 0.6 - w1)
        cloud = smoothstep(0.45, 0.9, n) * (0.5 + 0.5 * n2)
        core = np.exp(-(r * 2.2) ** 2) * 0.5
        dens = np.clip(cloud * 0.7 + core * cloud, 0, 1)
        pink = rgb(255, 70, 170)
        violet = rgb(110, 50, 255)
        cyan = rgb(60, 230, 255)
        color = mix(mix(violet, pink, n2), cyan, smoothstep(0.72, 0.95, n) * 0.6)
        color = color * (0.45 + 0.55 * cloud[..., None])
        color = mix(color, rgb(255, 240, 255), core)
        tw = 0.5 + 0.5 * np.sin(t * 4 + self.col * 1.7 + self.row * 3.1)
        st = self.stars & (dens < 0.3)
        dens = np.where(st, 0.3 + 0.6 * tw, dens)
        color = np.where(st[..., None], np.array([0.85, 0.85, 1.0], np.float32), color)
        return dens.astype(np.float32), color.astype(np.float32)

    def r_title(self, dt):
        t = self.t
        C, R = self.COLS, self.ROWS
        m = self.text_mask
        # «съезжающие» строки текста
        g = np.random.default_rng(int(t * 12))
        m = m.copy()
        for _ in range(4):
            r0 = int(g.integers(0, R))
            h = int(g.integers(1, 4))
            m[r0:r0 + h] = np.roll(m[r0:r0 + h], int(g.integers(-10, 11)), axis=1)
        reveal = smoothstep(0.0, 0.8, self.scene_t)
        mask = (m > 0.5) & (self.col < C * reveal * 1.05)
        scan = 0.75 + 0.25 * np.sin(self.row * 2.0 - t * 12)
        dens = np.where(mask, 0.55 + 0.4 * scan, 0.0)
        red = rgb(255, 30, 50)
        color = np.where(mask[..., None], red, 0.0)
        cursor = (int(t * 2) % 2 == 0)
        # мигающий курсор после текста
        cols = np.where(self.text_mask.max(0) > 0.4)[0]
        if len(cols) and cursor and reveal >= 1:
            rows = np.where(self.text_mask.max(1) > 0.4)[0]
            x0 = min(cols.max() + 3, C - 4)
            dens[rows.min():rows.max() + 1, x0:x0 + 3] = 0.9
            color[rows.min():rows.max() + 1, x0:x0 + 3] = red
        noise = (self.rng.random((R, C)) > 0.993) * 0.25
        dens = np.maximum(dens, noise)
        return dens.astype(np.float32), color.astype(np.float32)

    # ------------------------------------------------------------------ hud
    def hud(self, fps, screen_pos):
        Rr, X = "\x1b[31m", "\x1b[0m"
        bar = "".join("#" if i == self.scene else "." for i in range(len(self.SCENES)))
        return [
            f"{Rr}[RENDER]{X} art made with code ~  |  {fps:4.1f} FPS  |  [{bar}] {self.SCENES[self.scene]:<6}",
            f"{Rr}[CUT]{X}    auto={'ON ' if self.auto else 'OFF'}  every {CUT_EVERY:.1f}s  |  "
            f"mouse=({self.mx:+.2f},{self.my:+.2f})",
        ]


if __name__ == "__main__":
    run(CodeMontage(" ".join(sys.argv[1:]) or "art made with code ~"))

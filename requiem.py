"""
requiem.py — короткий ASCII-фильм (~29 с), собранный из сцен этой папки.

    1. CANDLE   0.0 – 3.4   свеча горит в темноте, начинает шататься
    2. FALL     3.4 – 7.8   падает; огонь разбегается от края до края и встаёт стеной
    3. REAPER   7.8 – 12.8  из пламени поднимается Смерть с косой, в капюшоне загораются глаза
    4. EYE     12.8 – 16.0  склейка: в темноте открывается кровавый глаз и смотрит на тебя
    5. ASH     16.0 – 18.6  свеча снова стоит; тлеет фитиль, дым, «memento mori»
    6. PHOENIX 18.6 – 25.6  уголёк вспыхивает — из пламени рождается феникс, расправляет крылья
    7. REBIRTH 25.6 – 28.6  феникс ныряет в фитиль, свеча снова горит, «resurgam» -> по кругу

Установка:   pip install pygame numpy
Запуск:      python requiem.py               — в окне, по кругу
             python requiem.py --record      — записать один проход в кадры
                                               requiem_frames/00000.png ... (30 к/с)
Сборка видео из кадров (если стоит ffmpeg):
             ffmpeg -framerate 30 -i requiem_frames/%05d.png -pix_fmt yuv420p requiem.mp4

Управление:
    Space           — пауза
    ← / →           — предыдущий / следующий кадр-сцена
    R               — с начала
    P / F12         — скриншот
    Esc             — выход
"""

import math
import sys

import numpy as np

from ascii_engine import blur, make_fbm, mix, rgb, run, sample, smoothstep
from crimson_eye import CrimsonEye
from ember_candle import EmberCandle, fire_color

SHOTS = [("CANDLE", 0.0), ("FALL", 3.4), ("REAPER", 7.8), ("EYE", 12.8), ("ASH", 16.0),
         ("PHOENIX", 18.6), ("REBIRTH", 25.6)]
LENGTH = 28.6
BONE = rgb(214, 200, 190)
STEEL = rgb(170, 190, 200)
EYE_RED = rgb(255, 40, 30)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Requiem:
    TITLE = "Requiem"
    COLS, ROWS = 224, 96
    CELL_W, CELL_H = 6, 10
    RAMP = " .'`,:;-~^+*=!|/ilrxzcoaesvnuXKAHN#%&@"

    def __init__(self, record=False):
        self.banner = f"[ENGINE] Requiem :: {LENGTH:.0f}s ASCII short ({self.COLS * self.ROWS:,} glyphs)"
        if record:
            self.FIXED_DT = 1 / 30
            self.record_dir = "requiem_frames"
        self.record = record
        self.done = False
        C, R = self.COLS, self.ROWS
        self.asp = self.CELL_W / self.CELL_H
        self.col = np.arange(C, dtype=np.float32)[None, :].repeat(R, 0)
        self.row = np.arange(R, dtype=np.float32)[:, None].repeat(C, 1)
        self.x = (self.col + 0.5 - C / 2) * self.asp / (R / 2)      # высота окна = 2
        self.y = (self.row + 0.5 - R / 2) / (R / 2)
        self.tex = make_fbm(256, 4, 8, seed=21)
        self.rng = np.random.default_rng(66)
        self.letterbox = (self.row < 5) | (self.row >= R - 5)
        self.paused = False

    def setup(self, renderer):
        self.ren = renderer
        self.memento = self._text("memento mori", 120, 0.30)
        self.resurgam = self._text("resurgam", 120, 0.24)
        self.restart()

    def restart(self):
        self.t = 0.0
        self.shot = -1
        self.cut_glitch = 0.0
        self.cut_seed = 0
        self.candle = EmberCandle()
        self.candle.setup(self.ren)
        self.candle.set_phase("burn")
        self.candle.flame = 1.0
        self.candle.fade_in = 0.0
        self.eye = None
        self.ash_candle = None
        self.ash = np.zeros((0, 3), np.float32)               # x, y, скорость
        self.eyes_on = 0.0
        self.embers = np.zeros((0, 5), np.float32)          # x, y, vx, vy, life (в клетках)
        self.ph = dict(x=0.0, y=0.0, s=0.0, spread=0.0, phase=0.0, alpha=0.0)

    def _text(self, s, size, y_frac):
        import pygame
        C, R = self.COLS, self.ROWS
        font = None
        for name in ("impact", "arialblack", "georgia", "dejavuserif"):
            p = pygame.font.match_font(name, bold=True)
            if p:
                font = pygame.font.Font(p, size)
                break
        font = font or pygame.font.Font(None, size)
        parts = [font.render(ch, True, (255, 255, 255)) for ch in s]
        gap = int(size * 0.22)
        surf = pygame.Surface((sum(p.get_width() + gap for p in parts), max(p.get_height() for p in parts)),
                              pygame.SRCALPHA)
        x = 0
        for p in parts:
            surf.blit(p, (x, 0))
            x += p.get_width() + gap
        k = C * 0.62 / surf.get_width()
        w, h = int(surf.get_width() * k), max(4, int(surf.get_height() * k * self.asp * 1.6))
        surf = pygame.transform.smoothscale(surf, (w, h))
        a = pygame.surfarray.array_alpha(surf).T.astype(np.float32) / 255
        m = np.zeros((R, C), np.float32)
        y0, x0 = int(R * y_frac - h / 2), (C - w) // 2
        m[y0:y0 + h, x0:x0 + w] = a
        return m

    # ------------------------------------------------------------------ input
    def on_key(self, key):
        import pygame
        if key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.restart()
        elif key in (pygame.K_RIGHT, pygame.K_LEFT):
            i = max(0, self.shot) + (1 if key == pygame.K_RIGHT else -1)
            i = min(max(i, 0), len(SHOTS) - 1)
            self.jump(SHOTS[i][1] + 0.01)

    def on_click(self, mouse):
        pass

    def jump(self, t_target):
        """Перемотка: прогоняем симуляцию до нужного момента (быстро, без отрисовки)."""
        self.restart()
        dt = 1 / 30
        while self.t < t_target:
            self._advance(dt, render=False)

    # ------------------------------------------------------------------ timeline
    def shot_at(self, t):
        i = 0
        for k, (_, start) in enumerate(SHOTS):
            if t >= start:
                i = k
        return i

    def update(self, dt, mouse, mouse_down=False):
        if self.paused:
            dt = 0.0
        return self._advance(dt, render=True)

    def _advance(self, dt, render=True):
        self.t += dt
        t = self.t
        if t > LENGTH:
            if self.record:
                self.done = True
            self.restart()
            t = self.t
        i = self.shot_at(t)
        if i != self.shot:
            self.shot = i
            self.cut_glitch = 1.0 if i > 0 else 0.0
            self.cut_seed = int(self.rng.integers(1 << 30))
        self.cut_glitch = max(0.0, self.cut_glitch - dt * 3.0)
        name, start = SHOTS[i]
        lt = t - start
        frame = getattr(self, "s_" + name.lower())(dt, lt, t, render)
        if not render:
            return None

        dens, color = frame["dens"], frame["color"]
        # общий финальный проход: каше, зерно, затемнение в конце
        fade = 1.0 - smoothstep(LENGTH - 1.6, LENGTH - 0.2, t)
        fade *= smoothstep(0.0, 1.2, t)
        grain = (self.rng.random(dens.shape, dtype=np.float32) > 0.996) * 0.12
        dens = np.where(self.letterbox, 0.0, np.maximum(dens * fade, grain * fade))
        frame["dens"] = dens.astype(np.float32)
        frame["color"] = color
        frame["glitch"] = max(frame.get("glitch", 0.0), self.cut_glitch)
        if self.cut_glitch > 0:
            frame["glitch_seed"] = self.cut_seed + int(t * 30)
            frame["chroma"] = frame.get("chroma", 0.1) + 0.6 * self.cut_glitch
        return frame

    # ------------------------------------------------------------------ 1. CANDLE
    def s_candle(self, dt, lt, t, render):
        c = self.candle
        if lt > 1.6 and c.phase == "burn":
            c.set_phase("wobble")
            c.phase_t = 0.4                      # короче, чем в интерактивной сцене
        return self._candle_frame(c, dt, render)

    def _candle_frame(self, c, dt, render):
        fr = c.update(dt, (-9999, -9999), False)
        return fr if render else None

    # ------------------------------------------------------------------ 2. FALL
    def s_fall(self, dt, lt, t, render):
        c = self.candle
        if c.phase in ("blaze", "fall") and c.fire > 0:
            c.spread += dt * 40                  # разбегается быстрее
            c.fire = min(1.0, c.fire + dt * 0.4)
        # вторая половина: огонь встаёт стеной
        c.decay = 0.075 - 0.047 * ease((lt - 2.0) / 2.0)
        fr = self._candle_frame(c, dt, render)
        if fr is not None:
            fr["glow"] = 0.14 + 0.08 * ease((lt - 2.0) / 2.0)
            shake = ease((lt - 2.6) / 1.6)
            if shake > 0 and self.rng.random() < dt * 6 * shake:
                self.cut_glitch = max(self.cut_glitch, 0.35)
                self.cut_seed = int(self.rng.integers(1 << 30))
        return fr

    # ------------------------------------------------------------------ 3. REAPER
    def reaper_mask(self, cy, s, lt):
        """Силуэт Смерти: капюшон, балахон с рваным подолом, рука, коса.
        Возвращает (body, void, blade, eye_l, eye_r) — булевы/float маски."""
        x, y = self.x, self.y
        X = (x + 0.22) / s                            # чуть левее: фигура + коса по центру
        Y = (y - cy) / s
        sway = 0.02 * math.sin(lt * 1.3)
        Xs = X - sway * (1 - Y)

        # капюшон: узкий, с мягким острым верхом, голова чуть склонена вперёд
        hood = (Xs / 0.19) ** 2 + ((Y + 0.02) / 0.26) ** 2 < 1
        tip = ((Xs + 0.05) / 0.12) ** 2 + ((Y + 0.20) / 0.17) ** 2 < 1
        drape = (Y > 0.0) & (Y < 0.30) & (np.abs(Xs) < 0.19 + 0.45 * np.clip(Y, 0, None))
        # балахон, расширяется книзу, подол рваный и колышется
        rag = 0.05 * np.sin(Y * 23 + lt * 3) + 0.05 * (sample(self.tex, X * 0.6, Y * 0.3 - lt * 0.15) - 0.5)
        half = 0.31 + 0.26 * np.clip(Y - 0.2, 0, None) + rag * np.clip(Y, 0, None)
        robe = (Y > 0.18) & (np.abs(Xs) < half) & (Y < 2.8)
        shoulder = ((Xs / 0.36) ** 2 + ((Y - 0.30) / 0.15) ** 2) < 1
        # древко
        px0, py0, px1, py1 = 0.64, 1.9, 0.55, -0.64
        ux, uy = px1 - px0, py1 - py0
        tp = np.clip(((X - px0) * ux + (Y - py0) * uy) / (ux * ux + uy * uy), 0, 1)
        dpole = np.hypot(X - (px0 + tp * ux), Y - (py0 + tp * uy))
        pole = dpole < 0.022
        # рука к косе (рукав-капсула, расширяется к манжете) и костлявая кисть на древке
        hx, hy = 0.585, 0.06
        ax0, ay0 = 0.26, 0.32
        vx, vy = hx - 0.07 - ax0, hy + 0.03 - ay0
        tt = np.clip(((X - ax0) * vx + (Y - ay0) * vy) / (vx * vx + vy * vy), 0, 1)
        dist = np.hypot(X - (ax0 + tt * vx), Y - (ay0 + tt * vy))
        sleeve = dist < 0.07 + 0.05 * tt
        hand = ((X - hx) / 0.055) ** 2 + ((Y - hy) / 0.05) ** 2 < 1
        self._fingers = hand & (np.sin(Y * 160) > -0.2)
        # лезвие: от верха древка влево над головой, выгнуто вверх, режущая кромка снизу
        bcx, bcy = 0.30, 0.36
        br = math.hypot(px1 - bcx, py1 - bcy)
        th0 = math.atan2(py1 - bcy, px1 - bcx)
        dth = 0.78
        d = np.hypot(X - bcx, Y - bcy)
        th = np.arctan2(Y - bcy, X - bcx)
        u = (th0 - th) % (2 * np.pi)
        u = np.where(u > np.pi, u - 2 * np.pi, u) / dth                 # 0 у древка -> 1 у острия
        thick = 0.11 * np.clip(1 - u, 0, 1) ** 0.7
        blade = (u >= 0) & (u <= 1) & (d <= br) & (d >= br - thick)

        body = hood | tip | drape | robe | shoulder | sleeve | pole
        qv = (Xs / 0.12) ** 2 + ((Y - 0.06) / 0.16) ** 2
        void = qv < 1                                                      # тьма внутри капюшона
        e_l = np.exp(-(((Xs + 0.05) / 0.022) ** 2 + ((Y - 0.06) / 0.015) ** 2))
        e_r = np.exp(-(((Xs - 0.05) / 0.022) ** 2 + ((Y - 0.06) / 0.015) ** 2))

        # ---- объём: псевдо-нормали каждой части и свет от огня снизу-спереди
        L = np.array([0.30, 0.70, 0.65])
        L = L / np.linalg.norm(L)                     # x — вправо, y — вниз, z — к зрителю

        def lambert(nx, ny):
            nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
            return np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)

        # капюшон — сфера; внутренняя кромка у лица ловит свет снизу
        hood_l = lambert(np.clip(Xs / 0.19, -1, 1) * 0.9, np.clip((Y + 0.02) / 0.26, -1, 1) * 0.9)
        lip = np.exp(-((qv - 1.25) / 0.35) ** 2) * (Y > 0.0)
        hood_l = np.clip(hood_l * 0.8 + 0.6 * lip, 0, 1)
        # балахон — цилиндр со складками; во впадинах складок глубокая тень
        nxr = np.clip(Xs / np.maximum(half, 0.05), -1, 1)
        fold = np.sin(Xs * 24 + 3.0 * sample(self.tex, X * 0.4, Y * 0.12 + 0.3) + Y * 1.2 + 0.3 * math.sin(lt))
        robe_l = lambert(np.clip(nxr * 0.85 + 0.35 * fold, -0.99, 0.99), np.full_like(nxr, 0.15))
        robe_l = robe_l * (0.45 + 0.55 * (0.5 + 0.5 * fold) ** 1.5)
        # плечи — эллипсоид
        sh_l = lambert(np.clip(Xs / 0.36, -1, 1) * 0.9, np.clip((Y - 0.30) / 0.15, -1, 1) * 0.6)
        # рукав — цилиндр вдоль руки
        rr = np.clip(dist / (0.07 + 0.05 * tt), 0, 1)
        side = np.sign((X - (ax0 + tt * vx)) * -vy + (Y - (ay0 + tt * vy)) * vx)   # какая сторона рукава
        sl_l = np.sqrt(1 - rr * rr) * (0.6 + 0.4 * (side > 0))

        lam = np.zeros_like(X)
        lam = np.where(robe | drape, robe_l, lam)
        lam = np.where(shoulder & ~robe, sh_l, lam)
        lam = np.where(hood | tip, hood_l, lam)
        lam = np.where(sleeve, sl_l, lam)
        lam = np.where(pole, 0.25, lam)
        self._lam = lam

        floor = self.row > self.candle.base_row
        return body & ~floor, void, blade & ~floor, e_l + e_r, u

    def s_reaper(self, dt, lt, t, render):
        c = self.candle
        c.decay = 0.058 + 0.008 * math.sin(lt * 1.7)
        c.fire = 1.0
        c.spread = 400.0
        fr = self._candle_frame(c, dt, render)
        # пепел сверху
        if self.rng.random() < dt * 40:
            n = 3
            new = np.stack([self.rng.random(n) * self.COLS, self.rng.uniform(5, 30, n),
                            self.rng.uniform(3, 9, n)], 1).astype(np.float32)
            self.ash = np.concatenate([self.ash, new])[-500:]
        if len(self.ash):
            self.ash[:, 1] += self.ash[:, 2] * dt
            self.ash[:, 0] += np.sin(t * 1.5 + self.ash[:, 1] * 0.3) * dt * 4
            self.ash = self.ash[self.ash[:, 1] < self.ROWS]
        self.eyes_on = ease((lt - 2.2) / 0.5)
        if not render:
            return None

        dens, color = fr["dens"], fr["color"]
        heat = c.heat
        # марево: дым, подсвеченный огнём снизу, — на его фоне читается чёрный силуэт
        hz = 0.30 + 0.70 * smoothstep(0.0, 0.95, self.row / self.ROWS) ** 1.2
        hz = hz * (0.55 + 0.45 * sample(self.tex, self.col / 45 + t * 0.03, self.row / 18 + t * 0.2))
        sky = 0.34 * hz
        low = dens < sky
        dens = np.where(low, sky, dens)
        color = np.where(low[..., None], mix(rgb(50, 8, 6), rgb(200, 70, 20), np.clip(hz * 1.2, 0, 1)), color)

        rise = ease(lt / 3.2)
        cy = 1.85 - 1.80 * rise                       # поднимается из пламени
        s = 1.25 + 0.10 * ease((lt - 1.5) / 3.5)
        body, void, blade, eyes, u = self.reaper_mask(cy, s, lt)
        sil = body | blade

        # контровой свет: края силуэта подсвечены огнём сзади
        soft = blur(sil.astype(np.float32), 1)
        rim = sil & (soft < 0.86)
        fire_glow = np.clip(blur(heat, 3) * 3.0 + 0.25, 0, 1)
        # объёмная заливка: огонь снизу освещает складки, капюшон, рукав
        flick = 0.85 + 0.15 * math.sin(t * 11) * math.sin(t * 4.3)
        under = (0.25 + 0.75 * smoothstep(-0.7, 0.9, self.y)) * flick     # чем ниже, тем ближе к огню
        lit = np.clip(self._lam * under * (0.6 + 0.4 * fire_glow), 0, 1)
        dens = np.where(sil, 0.03 + 0.62 * lit ** 1.1, dens)
        color = np.where(sil[..., None], mix(rgb(20, 4, 6), rgb(215, 85, 30), np.clip(lit * 1.15, 0, 1)), color)
        dens = np.where(rim & ~blade, 0.35 + 0.45 * fire_glow, dens)
        color = np.where((rim & ~blade)[..., None], fire_color(0.45 + 0.35 * fire_glow), color)
        dens = np.where(void & body, 0.0, dens)
        fing = self._fingers                           # кости пальцев на древке
        dens = np.where(fing, 0.45 + 0.3 * fire_glow, dens)
        color = np.where(fing[..., None], mix(BONE * 0.5, BONE, fire_glow), color)

        # лезвие: холодная сталь с бегущим бликом
        glint = np.exp(-((u - ((lt * 0.45) % 1.4 - 0.2)) / 0.07) ** 2)
        bl = 0.30 + 0.25 * (u < 0.5) + 0.45 * glint
        dens = np.where(blade, bl, dens)
        color = np.where(blade[..., None], mix(STEEL * 0.6, rgb(240, 250, 255), glint), color)

        # глаза
        ev = eyes * self.eyes_on * (0.8 + 0.2 * math.sin(t * 9))
        on = ev > 0.25
        dens = np.where(on, np.clip(0.5 + 0.5 * ev, 0, 1), dens)
        color = np.where(on[..., None], mix(EYE_RED, rgb(255, 200, 150), np.clip(ev - 0.6, 0, 1)), color)

        # огонь перед подолом
        front = heat > 0.40
        dens = np.where(front, np.maximum(dens, heat ** 0.9), dens)
        color = np.where(front[..., None], fire_color(heat), color)

        # пепел
        if len(self.ash):
            ax = self.ash[:, 0].astype(np.int32) % self.COLS
            ay = self.ash[:, 1].astype(np.int32)
            dens[ay, ax] = np.maximum(dens[ay, ax], 0.30)
            color[ay, ax] = rgb(120, 110, 105)

        fr["dens"], fr["color"] = dens, color
        fr["glow"] = 0.18
        fr["chroma"] = 0.12
        if lt > 4.4:                                   # перед склейкой — нарастающий глитч
            fr["glitch"] = ease((lt - 4.4) / 0.6) * 0.8
            fr["glitch_seed"] = int(t * 40)
        return fr

    # ------------------------------------------------------------------ 4. EYE
    def s_eye(self, dt, lt, t, render):
        if self.eye is None:
            self.eye = CrimsonEye()
            self.eye.setup(self.ren)
            self.eye.next_blink = 1e9
        e = self.eye
        e.next_blink = 1e9
        opening = ease((lt - 0.15) / 0.7)
        closing = 1 - ease((lt - 2.7) / 0.6)
        e.lid_mul = max(0.0, opening * closing)
        # «смотрит на тебя»: курсор чуть в стороне от центра -> взгляд прямо и угроза
        wob = 6 * math.sin(lt * 2.0)
        fr = e.update(dt, (e.wpx / 2 + wob, e.hpx / 2), False)
        if not render:
            return None
        # отблеск пожара: оранжевое мерцание по нижнему краю
        flick = 0.5 + 0.5 * math.sin(t * 13) * math.sin(t * 5.1)
        warm = smoothstep(0.55, 1.0, self.row / self.ROWS) * (0.25 + 0.2 * flick)
        fr["color"] = mix(fr["color"], rgb(255, 120, 40), warm * (fr["dens"] > 0.05))
        return fr

    # ------------------------------------------------------------------ 5. ASH
    def s_ash(self, dt, lt, t, render):
        if self.ash_candle is None:
            self.ash_candle = EmberCandle()
            self.ash_candle.setup(self.ren)
            self.ash_candle.fade_in = 0.0
        c = self.ash_candle
        ember = 0.09 * (0.8 + 0.2 * math.sin(t * 7))
        c.flame_override = ember
        if self.rng.random() < dt * 14:
            wx, wy = c.wick_cell()
            c._puff(wx, wy - 1.5, 1)
            c.smoke[-1, 2] = self.rng.normal(0, 0.4)
        fr = self._candle_frame(c, dt, render)
        if not render:
            return None
        dens, color = fr["dens"], fr["color"]
        txt = self.memento
        k = ease((lt - 0.9) / 1.2) * (0.85 + 0.15 * sample(self.tex, t * 0.7, 0.3))
        m = txt > 0.5
        dens = np.where(m, np.maximum(dens, 0.40 * k), dens)
        color = np.where(m[..., None], mix(rgb(90, 20, 18), BONE, 0.55), color)
        fr["dens"], fr["color"] = dens, color
        fr["glow"] = 0.10
        return fr

    # ------------------------------------------------------------------ 6. PHOENIX
    def phoenix_field(self, px, py, s, spread, phase, t):
        """Огненная птица в нормализованных координатах.
        -> (E — яркость 0..1, T — «остывание» к багровому 0..1, eye — горящий глаз)."""
        X = (self.x - px) / s
        Y = (self.y - py) / s
        E = np.zeros_like(X)
        T = np.zeros_like(X)

        # туловище и грудь
        body = np.clip(1 - ((X / 0.065) ** 2 + ((Y - 0.06) / 0.21) ** 2), 0, 1) ** 0.6
        E = np.maximum(E, body)
        # голова в профиль (смотрит влево), клюв, хохолок-пламя
        head = np.clip(1 - (((X + 0.01) / 0.055) ** 2 + ((Y + 0.21) / 0.05) ** 2), 0, 1) ** 0.6
        neck = np.clip(1 - ((X / 0.04) ** 2 + ((Y + 0.12) / 0.09) ** 2), 0, 1) ** 0.6
        E = np.maximum(E, np.maximum(head, neck))
        beak = (X > -0.135) & (X < -0.05) & (np.abs(Y + 0.205) < 0.024 * (X + 0.135) / 0.085)
        E = np.where(beak, np.maximum(E, 0.75), E)
        for k in range(3):
            a = 1.15 - 0.38 * k + 0.08 * math.sin(t * 6 + k)
            ln = 0.11 + 0.05 * k
            bx0, by0 = 0.015 + 0.02 * k, -0.25
            dxp, dyp = math.cos(a) * ln, -math.sin(a) * ln
            tau = np.clip(((X - bx0) * dxp + (Y - by0) * dyp) / (ln * ln), 0, 1)
            d = np.hypot(X - (bx0 + tau * dxp), Y - (by0 + tau * dyp))
            plume = np.exp(-(d / (0.02 * (1 - 0.7 * tau) + 1e-3)) ** 2) * (1 - 0.5 * tau)
            E = np.maximum(E, plume)
            T = np.where(plume > 0.3, np.maximum(T, tau * 0.6), T)
        eye = np.exp(-(((X + 0.025) / 0.012) ** 2 + ((Y + 0.22) / 0.01) ** 2))

        # крылья
        folded = -1.35
        for sgn in (-1.0, 1.0):
            sx, sy = sgn * 0.04, -0.06
            a = folded + ((0.25 + 0.62 * math.sin(phase)) - folded) * spread
            L = 0.15 + 0.66 * spread
            ca, sa = math.cos(a), math.sin(a)
            dx = sgn * (X - sx)
            dy = -(Y - sy)
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            un = np.clip(u / L, 0, 1)
            v_lead = 0.06 * np.sin(np.pi * un) + 0.09 * un ** 2 * math.cos(phase) * spread
            chord = (0.06 + 0.27 * (1 - un) ** 0.5 * (0.3 + 0.7 * spread) + 0.12 * un ** 2)
            chord = chord * (0.78 + 0.22 * np.abs(np.sin(un * 26)))         # бахрома перьев
            inside = (u >= 0) & (u <= L) & (v <= v_lead) & (v >= v_lead - chord)
            w = np.clip((v - (v_lead - chord)) / np.maximum(chord, 1e-3), 0, 1)   # 1 — передний край
            feather = 0.55 + 0.45 * np.cos(un * 70) * (1 - w)
            n = sample(self.tex, un * 3 - t * 1.6 + sgn, v * 4 + t * 0.5)
            ew = np.clip((0.30 + 0.70 * w ** 0.7) * (0.6 + 0.4 * feather) * (0.7 + 0.55 * n), 0, 1)
            ew = np.where(inside, ew, 0.0)
            T = np.where(ew > E, (1 - w) * un, T)
            E = np.maximum(E, ew)

        # хвост — длинные огненные ленты
        for k in range(5):
            ln = 0.65 + 0.12 * (k % 3)
            Yt = Y - 0.24
            q = np.clip(Yt / ln, 0, 1)
            xc = (k - 2) * 0.07 * q + 0.06 * np.sin(Yt * 7 - t * 5 + k * 1.3) * q
            wd = 0.016 + 0.03 * q
            tail = np.exp(-((X - xc) / wd) ** 2) * (1 - q) ** 0.7 * (Yt >= 0) * (Yt <= ln)
            T = np.where(tail > E, q, T)
            E = np.maximum(E, tail * 0.9)

        flick = 0.85 + 0.15 * sample(self.tex, X * 2 + t * 0.7, Y * 2 - t * 1.3)
        return np.clip(E * flick, 0, 1), T, eye

    def _step_embers(self, dt):
        e = self.embers
        if len(e):
            e[:, 0] += e[:, 2] * dt / self.asp
            e[:, 1] += e[:, 3] * dt
            e[:, 3] += 5 * dt
            e[:, 4] -= dt
            self.embers = e[(e[:, 4] > 0) & (e[:, 1] < self.ROWS) & (e[:, 1] > 0)]

    def _burst(self, cx, cy, n, speed):
        a = self.rng.random(n) * 2 * np.pi
        v = self.rng.uniform(0.3, 1.0, n) * speed
        new = np.stack([np.full(n, cx), np.full(n, cy), np.cos(a) * v, np.sin(a) * v * 0.6 - 4,
                        self.rng.uniform(0.6, 1.6, n)], 1).astype(np.float32)
        self.embers = np.concatenate([self.embers, new])[-1200:]

    def _to_norm(self, col, row):
        return ((col + 0.5 - self.COLS / 2) * self.asp / (self.ROWS / 2),
                (row + 0.5 - self.ROWS / 2) / (self.ROWS / 2))

    def _to_cell(self, x, y):
        return (x * (self.ROWS / 2) / self.asp + self.COLS / 2, y * (self.ROWS / 2) + self.ROWS / 2)

    def s_phoenix(self, dt, lt, t, render):
        c = self.ash_candle
        ph = self.ph
        wx, wy = c.wick_cell()
        nx0, ny0 = self._to_norm(wx, wy)
        # уголёк разгорается в столб огня -> вспышка -> огонь уходит в птицу
        if lt < 1.4:
            c.flame_override = 0.09 + 2.4 * ease(lt / 1.4) ** 2
        else:
            c.flame_override = 0.05 + 2.4 * (1 - ease((lt - 1.4) / 0.5))
        if lt >= 1.4 and not ph.get("born"):
            ph["born"] = True
            self.cut_glitch, self.cut_seed = 0.7, int(self.rng.integers(1 << 30))
            self._burst(wx, wy - 8, 160, 40)
        rise = ease((lt - 1.4) / 2.2)
        dive = ease((lt - 6.0) / 0.9)
        big = ease((lt - 4.6) / 1.0) * (1 - dive)
        ph["alpha"] = ease((lt - 1.3) / 0.4)
        ph["spread"] = ease((lt - 1.6) / 1.6) * (1 + 0.15 * big) * (1 - 0.7 * dive)
        ph["s"] = (0.45 + 0.62 * ease((lt - 1.4) / 2.4) + 0.12 * big) * (1 - 0.85 * dive)
        ph["phase"] += dt * (3.0 + 1.8 * big)
        hover_y = -0.22 + 0.04 * math.sin(ph["phase"]) - 0.08 * big
        ph["y"] = (ny0 - 0.25) + (hover_y - (ny0 - 0.25)) * rise
        ph["y"] = ph["y"] + (ny0 - 0.05 - ph["y"]) * dive
        ph["x"] = (nx0 + 0.04 * math.sin(lt * 0.8) * rise) * (1 - dive) + nx0 * dive
        # искры с крыльев
        if ph["alpha"] > 0.5 and self.rng.random() < dt * 30:
            pcx, pcy = self._to_cell(ph["x"], ph["y"])
            n = 4
            sx = pcx + self.rng.normal(0, 30 * ph["s"] * ph["spread"] + 2, n)
            sy = pcy + self.rng.normal(0, 6 * ph["s"], n)
            new = np.stack([sx, sy, self.rng.normal(0, 6, n), self.rng.uniform(-6, 6, n),
                            self.rng.uniform(0.6, 1.5, n)], 1).astype(np.float32)
            self.embers = np.concatenate([self.embers, new])[-1200:]
        self._step_embers(dt)
        fr = self._candle_frame(c, dt, render)
        if not render:
            return None
        return self._draw_phoenix(fr, t, glow_scene=0.10 + 0.12 * ph["alpha"] * ph["spread"])

    def _draw_phoenix(self, fr, t, glow_scene=0.2):
        ph = self.ph
        dens, color = fr["dens"], fr["color"]
        if ph["alpha"] > 0.01 and ph["s"] > 0.02:
            E, T, eye = self.phoenix_field(ph["x"], ph["y"], ph["s"], ph["spread"], ph["phase"], t)
            E = E * ph["alpha"]
            # тёплый свет птицы на всей сцене
            halo = blur(E, 4)
            amb = np.clip(halo * 1.6, 0, 1) * 0.30
            low = dens < amb
            dens = np.where(low, amb, dens)
            color = np.where(low[..., None], mix(rgb(60, 14, 4), rgb(255, 150, 40), np.clip(halo * 2, 0, 1)), color)
            pc = fire_color(0.45 + 0.55 * E)
            pc = mix(pc, rgb(210, 30, 25), np.clip(T, 0, 1) * 0.65)
            on = E > 0.08
            dens = np.where(on, np.maximum(dens, np.clip(E ** 0.75, 0, 1)), dens)
            color = np.where(on[..., None], pc, color)
            eo = eye * ph["alpha"] > 0.4
            dens = np.where(eo, 1.0, dens)
            color = np.where(eo[..., None], rgb(255, 255, 240), color)
        if len(self.embers):
            ex = self.embers[:, 0].astype(np.int32)
            ey = self.embers[:, 1].astype(np.int32)
            ok = (ex >= 0) & (ex < self.COLS) & (ey >= 0) & (ey < self.ROWS)
            life = np.clip(self.embers[ok, 4], 0, 1)
            dens[ey[ok], ex[ok]] = np.maximum(dens[ey[ok], ex[ok]], 0.4 + 0.5 * life)
            color[ey[ok], ex[ok]] = fire_color(0.5 + 0.45 * life)
        fr["dens"], fr["color"] = dens, color
        fr["glow"] = glow_scene
        fr["chroma"] = 0.08
        return fr

    # ------------------------------------------------------------------ 7. REBIRTH
    def s_rebirth(self, dt, lt, t, render):
        c = self.ash_candle
        c.flame_override = 1.0 + 1.3 * (1 - ease(lt / 0.7))           # вспыхнула и успокоилась
        if not self.ph.get("landed"):
            self.ph["landed"] = True
            wx, wy = c.wick_cell()
            self._burst(wx, wy - 4, 120, 32)
        self.ph["alpha"] = 0.0
        self._step_embers(dt)
        fr = self._candle_frame(c, dt, render)
        if not render:
            return None
        fr = self._draw_phoenix(fr, t, glow_scene=0.16)
        dens, color = fr["dens"], fr["color"]
        k = ease((lt - 0.5) / 1.0) * (0.85 + 0.15 * sample(self.tex, t * 0.7, 0.6))
        m = self.resurgam > 0.5
        dens = np.where(m, np.maximum(dens, 0.55 * k), dens)
        color = np.where(m[..., None], mix(rgb(255, 140, 40), rgb(255, 225, 160), 0.5), color)
        fr["dens"], fr["color"] = dens, color
        return fr

    # ------------------------------------------------------------------ hud
    def hud(self, fps, screen_pos):
        Rr, X = "\x1b[31m", "\x1b[0m"
        name = SHOTS[max(self.shot, 0)][0]
        bar = int(self.t / LENGTH * 30)
        return [
            f"{Rr}[REQUIEM]{X} {name:<7} |  {fps:4.1f} FPS  |  [{'#' * bar}{'.' * (30 - bar)}] {self.t:5.1f}s",
            f"{Rr}[CTRL]{X}    space pause  |  <- -> shots  |  R restart"
            + ("  |  RECORDING -> requiem_frames/" if self.record else ""),
        ]


if __name__ == "__main__":
    run(Requiem(record="--record" in sys.argv), fps=30 if "--record" in sys.argv else 60)

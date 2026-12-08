"""
ascii_engine.py — общий движок для ASCII-анимаций (pygame + numpy).

Сцена отдаёт на каждый кадр две сетки размера (ROWS, COLS):
    dens — плотность 0..1  (какой глиф рисовать: пусто -> «тяжёлый» символ)
    rgb  — цвет 0..1       (каким цветом его красить)
а движок превращает их в картинку из глифов: свечение, сканлайны,
хроматическая аберрация, глитч-полосы, HUD в терминале, скриншоты.
"""

import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

DEFAULT_RAMP = " .'`,:;-~_=+*^!/|?ilrvxjtfcznuoaeskhdbpqgmwXKAHRDNMW#%&@"


# ----------------------------------------------------------------------------
# Процедурный шум
# ----------------------------------------------------------------------------
def _upsample(grid, size):
    n = grid.shape[0]
    x = np.arange(size, dtype=np.float32) * n / size
    i0 = np.floor(x).astype(np.int32)
    f = x - i0
    f = f * f * (3 - 2 * f)
    i1 = (i0 + 1) % n
    rows = grid[i0] * (1 - f)[:, None] + grid[i1] * f[:, None]
    return rows[:, i0] * (1 - f)[None, :] + rows[:, i1] * f[None, :]


def make_fbm(size=256, octaves=5, base=4, seed=0):
    """Бесшовный фрактальный шум 0..1."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    amp = total = 0.0
    amp = 1.0
    for o in range(octaves):
        out += amp * _upsample(rng.random((base * 2 ** o,) * 2, dtype=np.float32), size)
        total += amp
        amp *= 0.5
    out -= out.min()
    out /= out.max()
    return out


def sample(tex, u, v):
    """Билинейная выборка из бесшовной текстуры (1.0 = вся текстура)."""
    n = tex.shape[0]
    x = np.asarray(u, np.float32) * n
    y = np.asarray(v, np.float32) * n
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx, fy = x - x0, y - y0
    x0 = x0.astype(np.int32) % n
    y0 = y0.astype(np.int32) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
            + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    """Смешивание цветов: a, b — (3,) или (..., 3); t — (...)."""
    t = np.asarray(t, np.float32)[..., None]
    return a * (1 - t) + b * t


def rgb(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def blur(img, passes=2):
    """Дешёвое размытие по клеткам (box blur с заворотом краёв)."""
    out = img
    for _ in range(passes):
        out = (out + np.roll(out, 1, 0) + np.roll(out, -1, 0)) / 3
        out = (out + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 3
    return out


# ----------------------------------------------------------------------------
# Атлас глифов
# ----------------------------------------------------------------------------
def build_atlas(chars, cw, ch, bold=True):
    """Рисует символы в клетки cw x ch и сортирует по «заливке».
    Возвращает uint16 (n, cw, ch) с покрытием 0..255."""
    font = None
    for name in ("consolas", "cascadiamono", "couriernew", "dejavusansmono",
                 "liberationmono", "menlo", "monospace"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            font = pygame.font.Font(path, max(6, int(ch * 1.08)))
            break
    if font is None:
        font = pygame.font.Font(None, int(ch * 1.4))

    glyphs = []
    for c in dict.fromkeys(chars):
        cell = pygame.Surface((cw, ch), pygame.SRCALPHA)
        if c != " ":
            s = font.render(c, True, (255, 255, 255))
            cell.blit(s, ((cw - s.get_width()) // 2, (ch - s.get_height()) // 2))
        a = pygame.surfarray.array_alpha(cell).astype(np.float32) / 255.0
        glyphs.append(np.clip(a * 1.9, 0, 1))
    glyphs.sort(key=lambda a: a.mean())
    return (np.stack(glyphs) * 255).astype(np.uint16)


# ----------------------------------------------------------------------------
# Рендерер сетки
# ----------------------------------------------------------------------------
class GlyphRenderer:
    """Сетка глифов -> картинка.  Цвет каждой клетки квантуется через 3D-LUT
    (32x32x32) в палитру, а каждый глиф заранее покрашен во все цвета палитры,
    так что кадр — это одна выборка из готовых «плиток» (быстро)."""

    def __init__(self, cols, rows, cw, ch, chars=DEFAULT_RAMP, seed=1, levels=(9, 8, 8)):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        atlas = build_atlas(chars, cw, ch)
        self.n = atlas.shape[0]
        rng = np.random.default_rng(seed)
        self.dither = rng.random((rows, cols), dtype=np.float32) - 0.5

        # палитра — RGB-решётка 9x8x8 с шагом по гамме (в тёмных тонах шаг мельче,
        # иначе тёмно-коричневый проваливается в оливковый/серый)
        lr, lg, lb = levels
        G = 2.0
        ax = [np.linspace(0, 1, n) ** G for n in levels]
        pr, pg, pb = np.meshgrid(*ax, indexing="ij")
        pal = np.stack([pr, pg, pb], -1).reshape(-1, 3).astype(np.float32)
        self.k = pal.shape[0]
        q = ((np.arange(32, dtype=np.float32) + 0.5) / 32) ** (1 / G)
        self.lut = (np.rint(q * (lr - 1))[:, None, None] * lg * lb
                    + np.rint(q * (lg - 1))[None, :, None] * lb
                    + np.rint(q * (lb - 1))[None, None, :]).astype(np.int32)
        a = atlas.astype(np.float32) / 255.0                         # (n, cw, ch)
        tiles = pal[:, None, None, None, :] * a[None, ..., None] * 255
        self.tiles = tiles.reshape(-1, cw, ch, 3).astype(np.uint8)    # (k*n, cw, ch, 3)

        W, H = cols * cw, rows * ch
        self.size = (W, H)
        self.halo_surf = pygame.Surface((cols, rows))
        scan = np.full((W, H, 3), 255, np.uint8)
        scan[:, ch - 1::ch] = 205                                     # сканлайн внизу каждой строки
        self.scan_surf = pygame.surfarray.make_surface(scan)

    def compose(self, dens, color, glow=0.10, chroma=0.0, glitch=0.0, glitch_seed=0,
                dither=0.6, scanlines=True, surface=None, background=None):
        """dens (R,C) 0..1, color (R,C,3) 0..1 -> рисует в surface (или возвращает новый)."""
        dens = np.clip(dens, 0, 1)
        color = np.clip(color, 0, 1)

        # хроматическая аберрация на уровне клеток: левая кромка яркого — бирюзовая,
        # правая — красная (дешёвый VHS / ксерокс)
        if chroma > 0:
            lum = color.max(axis=2) * dens
            d = np.roll(lum, -1, 1) - np.roll(lum, 1, 1)
            lead = np.clip(d * 2.2, 0, 1) * chroma
            trail = np.clip(-d * 2.2, 0, 1) * chroma
            color = mix(color, np.array([0.30, 0.95, 0.92], np.float32), lead)
            color = mix(color, np.array([1.0, 0.10, 0.18], np.float32), trail)
            dens = np.maximum(dens, (lead + trail) * 0.55)

        # глитч: горизонтальные сдвиги полос
        if glitch > 0:
            g = np.random.default_rng(glitch_seed)
            dens = dens.copy()
            color = color.copy()
            for _ in range(int(2 + glitch * 9)):
                r0 = int(g.integers(0, self.rows))
                h = int(g.integers(1, 2 + int(6 * glitch)))
                s = int(g.integers(-18, 19) * glitch)
                dens[r0:r0 + h] = np.roll(dens[r0:r0 + h], s, axis=1)
                color[r0:r0 + h] = np.roll(color[r0:r0 + h], s, axis=1)
                if g.random() < 0.3:
                    color[r0:r0 + h] = color[r0:r0 + h] * 0.4 + np.array([0.3, 0.95, 0.9]) * 0.6 * g.random()

        idx = np.clip((dens * (self.n - 1) + 0.5 + self.dither * dither).astype(np.int32), 0, self.n - 1)
        c32 = np.minimum((color * 32).astype(np.int32), 31)
        pal_i = self.lut[c32[..., 0], c32[..., 1], c32[..., 2]]
        key = pal_i * self.n + idx

        img = self.tiles[key.T]                                      # (C, R, cw, ch, 3)
        img = img.transpose(0, 2, 1, 3, 4).reshape(self.size[0], self.size[1], 3)
        if glitch > 0.25:                                            # RGB-расслоение
            s = int(2 + 5 * glitch)
            img = img.copy()
            img[:, :, 0] = np.roll(img[:, :, 0], s, axis=0)
            img[:, :, 2] = np.roll(img[:, :, 2], -s, axis=0)

        if surface is None:
            surface = pygame.Surface(self.size)
        pygame.surfarray.blit_array(surface, img)

        if glow > 0:                                                 # мягкое свечение
            halo = np.clip(color * dens[..., None] * (glow * 255 * 2.5), 0, 255).astype(np.uint8)
            pygame.surfarray.blit_array(self.halo_surf, halo.transpose(1, 0, 2))
            small = pygame.transform.smoothscale(self.halo_surf, (self.cols // 2, self.rows // 2))
            big = pygame.transform.smoothscale(small, self.size)
            surface.blit(big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        if background is not None:
            surface.blit(background, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        if scanlines:
            surface.blit(self.scan_surf, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        return surface


# ----------------------------------------------------------------------------
# Курсор (на Windows — глобальный, даже вне окна)
# ----------------------------------------------------------------------------
class CursorHook:
    def __init__(self):
        self.win = False
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes
                self.ctypes, self.wintypes = ctypes, wintypes
                self.user32 = ctypes.windll.user32
                self.hwnd = pygame.display.get_wm_info()["window"]
                self.win = True
            except Exception:
                self.win = False

    def get(self):
        """((x, y) в координатах окна, (x, y) на экране)."""
        if self.win:
            pt = self.wintypes.POINT()
            self.user32.GetCursorPos(self.ctypes.byref(pt))
            screen = (pt.x, pt.y)
            self.user32.ScreenToClient(self.hwnd, self.ctypes.byref(pt))
            return (pt.x, pt.y), screen
        pos = pygame.mouse.get_pos()
        return pos, pos


# ----------------------------------------------------------------------------
# Главный цикл
# ----------------------------------------------------------------------------
def run(scene, fps=60):
    """scene должен иметь: TITLE, COLS, ROWS, CELL_W, CELL_H, RAMP (опц.),
    setup(renderer), update(dt, mouse, mouse_down) -> dict для compose,
    on_key(key), on_click(), hud() -> [строки], banner -> str.
    Необязательно: FIXED_DT (фиксированный шаг, для записи), record_dir
    (папка, куда сохранять каждый кадр PNG), done = True — завершить."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
        os.system("")

    pygame.init()
    W, H = scene.COLS * scene.CELL_W, scene.ROWS * scene.CELL_H
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(scene.TITLE)
    ren = GlyphRenderer(scene.COLS, scene.ROWS, scene.CELL_W, scene.CELL_H,
                        getattr(scene, "RAMP", DEFAULT_RAMP))
    scene.setup(ren)
    hook = CursorHook()
    clock = pygame.time.Clock()

    R, D, X = "\x1b[31m", "\x1b[2;37m", "\x1b[0m"
    print(f"{R}{scene.banner}{X}")
    hud_n = len(scene.hud(0.0, (0, 0)))
    print("\n" * (hud_n - 1))
    last = 0.0

    running = True
    while running:
        dt = min(clock.tick(fps) / 1000.0, 0.05)
        if getattr(scene, "FIXED_DT", None):
            dt = scene.FIXED_DT
        clicked = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_F12 or e.key == pygame.K_p:
                    name = f"{scene.TITLE.split()[0].lower()}_{int(time.time())}.png"
                    pygame.image.save(screen, name)
                    print(f"\n{D}[SHOT] {name}{X}\n" + "\n" * (hud_n - 1))
                else:
                    scene.on_key(e.key)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                clicked = True

        mouse, screen_pos = hook.get()
        if clicked:
            scene.on_click(mouse)
        frame = scene.update(dt, mouse, pygame.mouse.get_pressed()[0])
        ren.compose(surface=screen, **frame)
        pygame.display.flip()
        rec = getattr(scene, "record_dir", None)
        if rec:
            os.makedirs(rec, exist_ok=True)
            n = getattr(scene, "_rec_n", 0)
            pygame.image.save(screen, os.path.join(rec, f"{n:05d}.png"))
            scene._rec_n = n + 1
        if getattr(scene, "done", False):
            running = False

        now = time.time()
        if now - last > 0.15:
            last = now
            lines = scene.hud(clock.get_fps(), screen_pos)
            sys.stdout.write(f"\x1b[{len(lines)}F" + "".join(f"{ln}\x1b[K\n" for ln in lines))
            sys.stdout.flush()

    pygame.quit()
    print(f"{D}[ENGINE] shutdown{X}")


def snapshot(scene, path, frames=60, dt=1 / 60, mouse=None, on_frame=None):
    """Рендер без окна в PNG — для превью/проверки (SDL_VIDEODRIVER=dummy)."""
    pygame.init()
    W, H = scene.COLS * scene.CELL_W, scene.ROWS * scene.CELL_H
    pygame.display.set_mode((W, H))
    ren = GlyphRenderer(scene.COLS, scene.ROWS, scene.CELL_W, scene.CELL_H,
                        getattr(scene, "RAMP", DEFAULT_RAMP))
    scene.setup(ren)
    mouse = mouse or (W // 2, H // 2)
    frame = None
    for i in range(frames):
        if on_frame:
            on_frame(scene, i)
        frame = scene.update(dt, mouse, False)
    t0 = time.perf_counter()
    frame = scene.update(dt, mouse, False)
    t1 = time.perf_counter()
    surf = ren.compose(**frame)
    t2 = time.perf_counter()
    pygame.image.save(surf, path)
    return (t1 - t0) * 1000, (t2 - t1) * 1000

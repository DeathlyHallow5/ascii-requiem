"""Лунный лотос. ЛКМ — бросить камушек, C — палитра, Space — пауза, R — заново."""

from dataclasses import dataclass
import math

import numpy as np

from ascii_engine import make_fbm, mix, pygame, rgb, run, sample, smoothstep


NIGHT = (rgb(12, 21, 43), rgb(34, 91, 126), rgb(134, 184, 195))
DAWN = (rgb(35, 18, 38), rgb(112, 52, 94), rgb(247, 158, 111))

# Time and distance at each contact, followed by the height of the next hop.
CONTACTS = ((0.0, 0.0, 0.12), (0.50, 0.43, 0.077), (0.86, 0.71, 0.045),
            (1.10, 0.89, 0.025), (1.28, 1.0, 0.0))
SINK_TIME = 0.22


@dataclass(frozen=True)
class SkippingStone:
    launched: float
    x: float
    y: float
    dx: float
    dy: float

    def position(self, distance):
        return self.x + self.dx * distance, self.y + self.dy * distance

    def trajectory(self, age):
        for (start, near, height), (end, far, _) in zip(CONTACTS, CONTACTS[1:]):
            if age < end:
                progress = (age - start) / (end - start)
                distance = near + (far - near) * progress
                lift = 4 * height * progress * (1 - progress)
                return (*self.position(distance), lift, 1.0)
        opacity = max(0, 1 - (age - CONTACTS[-1][0]) / SINK_TIME)
        return (*self.position(1), 0.0, opacity)


class MoonLotus:
    TITLE = "Moonlotus - ASCII"
    COLS, ROWS = 192, 116
    CELL_W, CELL_H = 5, 7
    RAMP = " .`',:;~_-=+|*/itxzrsocvnhmadpXH#%&@"
    banner = "[MOONLOTUS] Procedural flower on water"

    def __init__(self):
        half_height = self.ROWS * self.CELL_H / 2
        x = ((np.arange(self.COLS, dtype=np.float32) + 0.5) * self.CELL_W
             - self.COLS * self.CELL_W / 2) / half_height
        y = (np.arange(self.ROWS, dtype=np.float32) + 0.5) * self.CELL_H / half_height - 1
        self.x, self.y = np.meshgrid(x, y)
        self.texture = make_fbm(size=128, seed=82)
        noise = np.random.default_rng(92).random(self.x.shape, dtype=np.float32)
        self.grain = noise
        self.stars = (noise > 0.993) & (self.y < -0.38)
        self.moon_texture = sample(self.texture, self.x * 2.6, self.y * 2.6)
        self.dawn = False
        self.reset()

    def reset(self):
        self.time = 0.0
        self.paused = False
        self.glitch = 0.0
        self.ripples = []
        self.stones = []

    def setup(self, renderer):
        pass

    def on_key(self, key):
        if key == pygame.K_c:
            self.dawn = not self.dawn
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.reset()
        elif key == pygame.K_g:
            self.glitch = 0.64

    def on_click(self, mouse):
        col, row = np.floor(np.asarray(mouse) / [self.CELL_W, self.CELL_H]).astype(int)
        if 0 <= col < self.COLS and 0 <= row < self.ROWS and self.y[row, col] > -0.34:
            x, y = float(self.x[row, col]), float(self.y[row, col])
            dx = 0.86 if x < 0 else -0.86
            dy = 0.11 * (1 - smoothstep(-0.31, -0.04, y)) - 0.35 * smoothstep(-0.29, 0.88, y)
            self.stones = [*self.stones[-3:], SkippingStone(self.time, x, y, dx, dy)]
            self.ripples = [*self.ripples[-23:], (x, y, self.time, 1.0)]

    def advance_stones(self, previous_time):
        for stone in self.stones:
            for index, (elapsed, distance, _) in enumerate(CONTACTS[1:], 1):
                contact = stone.launched + elapsed
                if previous_time < contact <= self.time:
                    self.ripples.append((*stone.position(distance), contact, 0.8**index))
        self.stones = [stone for stone in self.stones
                       if self.time - stone.launched < CONTACTS[-1][0] + SINK_TIME]
        self.ripples = [event for event in self.ripples if self.time - event[2] < 2.6][-24:]

    def water(self, t, flower_x, bloom):
        low, middle, high = DAWN if self.dawn else NIGHT
        x, y = self.x, self.y
        depth = np.maximum(0, y + 0.36)
        surface = smoothstep(-0.39, -0.32, y)
        skyline = -0.37 - (0.11 + 0.073 * np.sin(x * 13 + 0.7)) * smoothstep(0.13, 1.06, np.abs(x))
        shore = smoothstep(-0.018, 0.021, y - skyline)
        moon = np.hypot(x + 0.48, y + 0.68)
        disc = 1 - smoothstep(0.114, 0.126, moon)
        halo = np.exp(-(moon / 0.25) ** 2)
        star_brightness = (0.6 + 0.4 * np.sin(t * 1.5 + self.grain * 850)) * self.stars
        sky = (0.12 + 0.16 * halo) * (1 - 0.87 * shore) + star_brightness * 0.55
        sky = np.maximum(sky, disc * (0.64 + 0.32 * self.moon_texture))
        sky_color = mix(low, high, np.maximum(disc * 0.92, star_brightness * 0.72))

        flow = np.sin(depth**0.72 * 115 - t * 5 + x * 4 + np.sin(x * 18 + t * 0.75) * 0.9)
        texture = sample(self.texture, x * 1.7 + t * 0.042, depth**0.65 * 2.7 + t * 0.063)
        glints = smoothstep(0.45, 0.94, flow) * smoothstep(0.28, 0.81, texture)
        moon_path = np.exp(-((x + 0.48 + 0.025 * flow) / (0.055 + depth * 0.28)) ** 2)
        warm_path = np.exp(-((x - flower_x + 0.035 * flow) / (0.096 + depth * 0.24)) ** 2)
        warm_path *= smoothstep(0.45, 0.62, depth) * np.exp(-np.maximum(0, depth - 0.63) * 4) * bloom
        water_light = 0.24 + 0.32 * glints + moon_path * glints * 0.42
        water_color = mix(low, middle, 0.26 + 0.57 * glints)
        water_color = mix(water_color, high, moon_path * glints * 0.76)
        water_color = mix(water_color, rgb(234, 117, 127), warm_path * glints * 0.58)
        for cx, cy, launched, strength in self.ripples:
            age = t - launched
            r = np.hypot(x - cx, (y - cy) * 2.7)
            wave = np.exp(-((r - age * 0.42) / 0.022) ** 2) * max(0, 1 - age / 2.6) * strength
            water_light = np.maximum(water_light, wave * (0.85 + 0.10 * flow))
            water_color = mix(water_color, high, wave * 0.92)
            if age < 0.24:
                splash = np.zeros_like(x)
                for direction in (-1, 0, 1):
                    spread = direction * (0.012 + age * 0.19)
                    lift = age * (0.67 - 0.13 * abs(direction)) * (1 - age / 0.24)
                    drop = np.exp(-(((x - cx - spread) / 0.013)**2 + ((y - cy + lift) / 0.016)**2))
                    np.maximum(splash, drop, out=splash)
                splash *= strength * (1 - age / 0.24)
                water_light = np.maximum(water_light, splash)
                water_color = mix(water_color, rgb(192, 230, 238), splash)
        return sky * (1 - surface) + water_light * surface, mix(sky_color, water_color, surface)

    @staticmethod
    def paint(density, color, mask, light, tint):
        density[:] = density * (1 - mask) + light * mask
        color[:] = mix(color, tint, mask)

    def draw_stones(self, density, color, t):
        for stone in self.stones:
            age = t - stone.launched
            x, y, lift, opacity = stone.trajectory(age)
            size = 0.82 + 0.18 * smoothstep(-0.32, 0.74, y)
            shadow = np.exp(-(((self.x - x) / 0.050)**2 + ((self.y - y) / 0.018)**2))
            density *= 1 - shadow * opacity * (0.3 - lift)

            u = (self.x - x) / size
            v = (self.y - y + lift) / size + u * (0.16 * math.sin(age * 19))
            radius = np.hypot(u / 0.047, v / 0.028)
            shape = (1 - smoothstep(0.77, 1.12, radius)) * opacity
            sheen = np.exp(-(((u + 0.016) / 0.035)**2 + ((v + 0.012) / 0.019)**2))
            tint = mix(rgb(42, 48, 62), rgb(234, 237, 223), np.clip(0.20 + sheen * 0.72, 0, 1))
            self.paint(density, color, shape, 0.59 + sheen * 0.40, tint)

    def pad(self, density, color, x, y, width, height, notch, t):
        u, v = (self.x - x) / width, (self.y - y) / height
        angle = np.arctan2(v, u)
        radius = np.hypot(u, v)
        d = np.abs((angle - notch + math.pi) % math.tau - math.pi)
        cut = (1 - smoothstep(0.10, 0.22, d)) * smoothstep(0.12, 0.90, radius)
        mask = (1 - smoothstep(0.93, 1.04, radius)) * (1 - cut)
        veins = smoothstep(0.48, 0.95, np.sin(angle * 17 + radius * 2 + t * 0.16))
        mid = 0.22 + 0.32 * veins + 0.35 * smoothstep(0.80, 1.05, radius)
        tint = mix(rgb(18, 46, 42), rgb(98, 156, 123), mid)
        self.paint(density, color, mask, 0.43 + mid * 0.35, tint)

    def petal(self, density, color, start, tip, width, base, rim):
        dx, dy = tip - start
        length = max(0.001, math.hypot(dx, dy))
        px, py = self.x - start[0], self.y - start[1]
        u = (px * dx + py * dy) / length**2
        v = (px * dy - py * dx) / length
        arc = np.sin(math.pi * np.clip(u, 0, 1))
        flank = v / np.maximum(0.012, width * arc**0.87)
        mask = (1 - smoothstep(0.86, 1.15, np.abs(flank))) * smoothstep(-0.045, 0.05, u)
        mask *= 1 - smoothstep(0.96, 1.045, u)
        ribs = 0.5 + 0.5 * np.cos(flank * 10 + u * 5)
        lit = 0.22 + 0.38 * smoothstep(0.12, 0.95, u) + 0.15 * ribs + 0.16 * np.maximum(flank, 0)
        lit = np.clip(lit + 0.17 * smoothstep(0.63, 1.13, np.abs(flank)), 0, 1)
        tint = mix(base, rim, lit)
        self.paint(density, color, mask, 0.50 + lit * 0.51, tint)

    def flower(self, density, color, x, y, bloom, t):
        center = np.array([x, y])
        for layer, petals in enumerate((7, 5, 4)):
            for i in sorted(range(petals), key=lambda i: -abs(i - (petals - 1) / 2)):
                spread = (2 * i / (petals - 1)) - 1
                lift = (1 - spread**2) ** 0.65
                sway = 0.02 * math.sin(t * 1.2 + i * 0.8 + layer)
                open_x = spread * (0.47 - layer * 0.037)
                open_y = -0.077 - lift * (0.42 - layer * 0.18)
                tip = center + [open_x * bloom + sway, open_y * bloom - (1 - bloom) * (0.20 + lift * 0.09)]
                if layer == 2:
                    tip[1] += 0.16 * spread**2 * bloom
                base = rgb(98 + 19 * layer, 22 + 10 * layer, 61 - 8 * layer)
                rim = rgb(228 + 10 * layer, 138 + 21 * layer, 156 + 18 * layer)
                start = center + [spread * 0.041, 0.010 * layer]
                width = (0.053 + 0.041 * bloom) * (1 + layer * 0.12)
                self.petal(density, color, start, tip, width, base, rim)
            if layer == 1:
                core = np.hypot((self.x - x) / 0.108, (self.y - y + 0.105) / 0.057)
                mask = (1 - smoothstep(0.76, 1.04, core)) * bloom
                self.paint(density, color, mask, 0.74 + self.grain * 0.21, rgb(253, 195, 106))

    def update(self, dt, mouse, mouse_down):
        if not self.paused:
            previous_time = self.time
            self.time += dt
            self.glitch = max(0, self.glitch - dt * 2.7)
            self.advance_stones(previous_time)
        t = self.time
        bloom = 0.12 + 0.88 * smoothstep(0.5, 6.4, t)
        x, y = 0.23 + 0.022 * math.sin(t * 0.92), 0.40 + 0.012 * math.cos(t * 0.94)
        density, color = self.water(t, x, bloom)
        self.pad(density, color, -0.59, 0.56, 0.31, 0.094, -0.55, t)
        self.pad(density, color, x - 0.01, y + 0.018, 0.39, 0.103, 1.24, t)
        self.pad(density, color, 0.77, 0.74, 0.29, 0.078, -2.44, t)
        self.flower(density, color, x, y, bloom, t)
        self.draw_stones(density, color, t)
        density *= 0.89 + 0.17 * self.grain
        return dict(dens=density, color=color, glow=0.11, chroma=0.022,
                    glitch=self.glitch, glitch_seed=int(t * 30), scanlines=False)

    def hud(self, fps, screen_pos):
        return [
            f"[MOONLOTUS] {'DAWN' if self.dawn else 'NIGHT'}  |  {fps:4.1f} FPS",
            "LMB skip a stone  |  C palette  |  Space pause  |  R bloom again",
        ]


if __name__ == "__main__":
    run(MoonLotus())

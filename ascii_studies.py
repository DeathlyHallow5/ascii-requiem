"""Три процедурные ASCII-сцены. Запуск через launch.py."""

import argparse
import math

import numpy as np

from ascii_engine import blur, make_fbm, mix, pygame, rgb, run, sample, smoothstep


class Study:
    COLS, ROWS = 192, 112
    CELL_W, CELL_H = 5, 7
    RAMP = " .`',:;~_-=+|*/itxzrsocvnhmadpXH#%&@"
    controls = ""

    def __init__(self):
        half_height = self.ROWS * self.CELL_H / 2
        x = ((np.arange(self.COLS, dtype=np.float32) + 0.5) * self.CELL_W
             - self.COLS * self.CELL_W / 2) / half_height
        y = (np.arange(self.ROWS, dtype=np.float32) + 0.5) * self.CELL_H / half_height - 1
        self.x, self.y = np.meshgrid(x, y)
        self.grain = np.random.default_rng(551).random(self.x.shape, dtype=np.float32)
        self.texture = make_fbm(size=128, seed=39)
        self.nebula = sample(self.texture, self.x * 0.39, self.y * 0.57)
        self.alt = False
        self.reset()

    def setup(self, renderer):
        pass

    def reset(self):
        self.time = 0.0
        self.pulse_at = -10.0
        self.paused = False
        self.glitch = 0.0
        self.pointer = np.zeros(2)

    def on_click(self, mouse):
        self.pulse_at = self.time

    def on_key(self, key):
        if key == pygame.K_c:
            self.alt = not self.alt
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.reset()
        elif key == pygame.K_g:
            self.glitch = 0.65

    def hud(self, fps, screen_pos):
        return [
            f"[{self.TITLE.split()[0].upper()}]  {fps:4.1f} FPS",
            f"{self.controls}  |  C palette  |  Space pause  |  R reset",
        ]

    def update(self, dt, mouse, mouse_down):
        if not self.paused:
            self.time += dt
            self.glitch = max(0, self.glitch - dt * 2.8)
            size = np.array([self.COLS * self.CELL_W, self.ROWS * self.CELL_H])
            target = np.clip(np.asarray(mouse) / size, 0, 1) * 2 - 1
            self.pointer = mix(self.pointer, target, 1 - math.exp(-dt * 3.5))
            self.advance(dt)
        density, color = self.render()
        return dict(dens=density, color=color, glow=0.10, chroma=0.024,
                    scanlines=False, glitch=self.glitch, glitch_seed=int(self.time * 30))

    def advance(self, dt):
        pass

    def backdrop(self, dark, lit):
        stars = self.grain > 0.994
        haze = smoothstep(0.30, 0.86, self.nebula) * np.exp(-0.49 * (self.x**2 + self.y**2))
        flicker = 0.71 + 0.25 * np.sin(self.grain * 571 + self.time * 1.5)
        return 0.10 + haze * 0.16 + stars * flicker * 0.53, mix(dark, lit, haze * 0.3 + stars * 0.62)

    @staticmethod
    def paint(density, color, mask, light, tint):
        density[:] = density * (1 - mask) + light * mask
        color[:] = mix(color, tint, mask)

    def filament(self, density, color, x1, y1, x2, y2, width, tint):
        dx, dy = x2 - x1, y2 - y1
        x, y = self.x - x1, self.y - y1
        u = np.clip((x * dx + y * dy) / max(dx**2 + dy**2, 1e-6), 0, 1)
        distance = np.hypot(x - u * dx, y - u * dy)
        self.paint(density, color, 1 - smoothstep(width * 0.5, width * 1.4, distance), 0.77, tint)


class Ringfall(Study):
    TITLE = "Ringfall - ASCII"
    banner = "[RINGFALL] A gas giant and its dust rings"
    controls = "Mouse tilts orbit  |  LMB sends a wave through the rings"

    def render(self):
        t = self.time
        density, color = self.backdrop(rgb(5, 10, 25), rgb(55, 96, 143))
        if self.alt:
            band_low, band_high, ring_low, ring_high = (
                rgb(27, 38, 91), rgb(146, 217, 240), rgb(75, 38, 102), rgb(250, 162, 202))
        else:
            band_low, band_high, ring_low, ring_high = (
                rgb(118, 39, 39), rgb(255, 213, 147), rgb(17, 74, 113), rgb(155, 232, 247))
        angle = -0.31 + 0.29 * self.pointer[0]
        c, s = math.cos(angle), math.sin(angle)
        opening = 0.40 + 0.20 * self.pointer[1] + 0.045 * math.sin(t * 0.55)
        tilt = math.sqrt(1 - opening**2)
        x, y = self.x + 0.01, self.y + 0.035
        u, v = x * c + y * s, -x * s + y * c
        disk = np.hypot(u, v)
        radius = 0.435
        z = np.sqrt(np.maximum(0, radius**2 - disk**2))
        latitude = (-v * tilt + z * opening) / radius
        light_x, light_y, light_z = -0.52, -0.55, 0.65
        light = np.clip((u * light_x + v * light_y + z * light_z) / radius, 0, 1)
        long = np.arctan2(u, z) / math.tau
        clouds = sample(self.texture, long + t * 0.044, latitude * 0.34)
        bands = 0.50 + 0.29 * np.sin(latitude * 34 + clouds * 3.6)
        bands += 0.13 * np.sin(latitude * 75 - clouds * 6)
        eye_x = (long - t * 0.038 + 0.55) % 1 - 0.5
        storm = np.exp(-((eye_x / 0.063)**2 + ((latitude + 0.24) / 0.14)**2) * 1.7)
        bands *= 1 - 0.58 * storm
        sphere = mix(band_low, band_high, np.clip(bands, 0, 1)) * (0.25 + 0.75 * light[..., None])

        ring_v = v / opening
        ring_radius = np.hypot(u, ring_v)
        ring_z = ring_v * tilt
        ring_mask = smoothstep(0.53, 0.57, ring_radius) * (1 - smoothstep(1.02, 1.09, ring_radius))
        gaps = 1 - 0.91 * np.exp(-((ring_radius - 0.81) / 0.023)**2)
        gaps *= 1 - 0.85 * np.exp(-((ring_radius - 0.95) / 0.012)**2)
        lanes = 0.55 + 0.22 * np.sin(ring_radius * 123) + 0.11 * np.sin(ring_radius * 240)
        lanes *= 0.64 + 0.36 * self.grain
        nearest = np.maximum(0, -(u * light_x + v * light_y + ring_z * light_z))
        shadow = np.sqrt((u + nearest * light_x)**2 + (v + nearest * light_y)**2
                         + (ring_z + nearest * light_z)**2)
        ring_light = lanes * (0.22 + 0.78 * smoothstep(0.38, 0.48, shadow))
        age = t - self.pulse_at
        pulse = np.exp(-((ring_radius - (0.53 + 0.75 * age)) / 0.035)**2)
        ring_light = np.clip(ring_light + pulse * 0.82, 0, 1)
        ring_color = mix(ring_low, ring_high, ring_light)

        # Draw the far ring, then the globe, then ring fragments in front.
        foreground = smoothstep(-0.012, 0.015, ring_z - z)
        rings = ring_mask * gaps * np.minimum(1, 0.46 + lanes * 0.65)
        self.paint(density, color, rings * (1 - foreground), 0.36 + ring_light * 0.61, ring_color)
        edge = 1 - smoothstep(radius - 0.012, radius + 0.012, disk)
        self.paint(density, color, edge, 0.44 + light * 0.53, sphere)
        limb = np.exp(-((disk - radius) / 0.012)**2) * (0.25 + light * 0.39) * 0.55
        self.paint(density, color, limb, 0.83, mix(band_high, ring_high, 0.28))
        self.paint(density, color, rings * foreground, 0.36 + ring_light * 0.61, ring_color)

        orbit = t * 0.37 + 2.12
        moon_u, moon_y, moon_z = (math.cos(orbit) * 0.96, math.sin(orbit) * 0.96 * opening,
                                   math.sin(orbit) * 0.96 * tilt)
        mx, my = u - moon_u, v - moon_y
        moon = np.hypot(mx, my)
        visible = 1 - edge if moon_z < 0 else 1.0
        moon_mask = (1 - smoothstep(0.032, 0.044, moon)) * visible
        moon_light = smoothstep(-0.024, 0.018, -mx - my * 0.42)
        self.paint(density, color, moon_mask, 0.6 + moon_light * 0.37,
                   mix(rgb(72, 81, 103), rgb(231, 231, 214), moon_light))
        return density, color


class LanternMoth(Study):
    TITLE = "Lanternmoth - ASCII"
    COLS, ROWS = 206, 132
    CELL_W, CELL_H = 5, 6
    banner = "[LANTERNMOTH] A moth that follows the light"
    controls = "Mouse guides the moth  |  LMB lights a lantern"

    def reset(self):
        super().reset()
        self.position = np.zeros(2)
        self.lantern = np.zeros(2)
        self.trail = np.zeros((12, 2))
        self.trail_at = 0.0
        self.trail_count = 0

    def on_click(self, mouse):
        super().on_click(mouse)
        width, height = self.COLS * self.CELL_W, self.ROWS * self.CELL_H
        self.lantern = np.clip((np.asarray(mouse) - [width / 2, height / 2]) / (height / 2),
                               [-1.12, -0.88], [1.12, 0.88])

    def advance(self, dt):
        age = self.time - self.pulse_at
        if age < 3.0:
            orbit_center = np.clip(self.lantern, [-0.48, -0.37], [0.48, 0.37])
            target = orbit_center + np.array([math.cos(age * 4.2) * 0.19, math.sin(age * 4.2) * 0.13])
        else:
            target = self.pointer * [0.42, 0.35] + [0.055 * math.cos(self.time * 0.82), 0.04 * math.sin(self.time)]
        if self.time >= self.trail_at and np.linalg.norm(target - self.position) > 0.085:
            self.trail = np.roll(self.trail, -1, axis=0)
            self.trail[-1] = self.position
            self.trail_count = min(len(self.trail), self.trail_count + 1)
            self.trail_at = self.time + 0.08
        elif self.time > self.trail_at + 0.1 and self.trail_count:
            self.trail_count -= 1
            self.trail_at = self.time
        self.position = mix(self.position, target, 1 - math.exp(-dt * 2.9))

    def wing(self, density, color, x, y, compression, face, hind):
        span = 0.63 if hind else 0.83
        u = x / (span * compression)
        arc = np.maximum(0, np.sin(math.pi * np.clip(u, 0, 1)))
        curve = (0.12 + 0.19 * u if hind else -0.04 - 0.60 * u + 0.12 * u**2)
        curve += (1 - compression) * u * 0.12 * face
        width = (0.28 if hind else 0.33) * arc**(0.68 if hind else 0.53)
        flank = (y - curve) / np.maximum(0.015, width)
        lace = smoothstep(0.50, 0.91, u) * 0.065 * np.cos(u * 64 + 0.42 * face)
        flank *= 1 + lace * (0.7 if hind else 1.0)
        mask = (1 - smoothstep(0.86, 1.09, np.abs(flank))) * smoothstep(-0.018, 0.04, u)
        mask *= 1 - smoothstep(0.98, 1.02, u)
        if hind:
            tail_y = (y - 0.28) / 0.28
            tail_x = (u - 0.70 + tail_y * 0.19) / np.maximum(0.016, 0.14 * (1 - tail_y))
            tail = ((1 - smoothstep(0.64, 1.08, np.abs(tail_x))) * smoothstep(0.02, 0.28, tail_y)
                    * (1 - smoothstep(0.87, 1, tail_y)))
            mask = np.maximum(mask, tail)
        ray = np.arctan2(y - (0.03 if hind else -0.05), np.maximum(0.018, x))
        veins = 1 - smoothstep(0.04, 0.17, np.abs(np.sin(ray * 16 + u * 1.32)))
        edge = smoothstep(0.67, 1.0, np.abs(flank))
        scale_texture = np.sin(u * 135 + flank * 25) * np.sin(flank * 88 - u * 21)
        satin = 0.29 + 0.35 * arc + 0.07 * scale_texture + 0.16 * self.grain
        satin *= (1 - veins * 0.48) * (1 - edge * 0.52)
        band = np.exp(-((u - (0.57 + 0.12 * flank)) / 0.13)**2)
        iris = np.hypot((u - 0.66) / 0.13, (flank - 0.24) / 0.51)
        eye = (np.exp(-((iris - 0.66) / 0.20)**2) + 0.83 * np.exp(-((iris - 0.21) / 0.14)**2)
               if hind else np.exp(-((iris - 0.82) / 0.18)**2) * 0.32)
        fringe = np.exp(-((np.abs(flank) - 0.92) / 0.073)**2) * (0.25 + 0.75 * self.grain**2)
        if self.alt:
            base, bright, eyespot = rgb(25, 68, 61), rgb(181, 244, 154), rgb(253, 174, 85)
        else:
            base, bright, eyespot = rgb(28, 19, 110), rgb(108, 236, 250), rgb(238, 144, 182)
        tint = mix(base, bright, np.clip(satin * (0.78 + compression * 0.30) + band * 0.29, 0, 1))
        tint = mix(tint, eyespot, np.clip(eye * 0.74, 0, 1))
        tint = mix(tint, rgb(203, 242, 235), fringe * 0.68)
        glow = np.clip(0.40 + satin * 0.55 + band * 0.1 + fringe * 0.24, 0, 1)
        self.paint(density, color, mask, glow, tint)

    def render(self):
        t = self.time
        density, color = self.backdrop(rgb(5, 9, 17), rgb(37, 75, 110))
        lower = smoothstep(0.30, 0.94, self.y)
        foliage = lower * smoothstep(0.38, 0.75, self.nebula) * 0.49
        self.paint(density, color, foliage, 0.24, rgb(17, 51, 49))
        for i in range(self.trail_count):
            point = self.trail[-1 - i]
            angle = i * 2.399 + t * 1.1
            dust = point + np.array([math.cos(angle), math.sin(angle)]) * (0.10 + i * 0.017)
            mote = np.exp(-(((self.x - dust[0]) / 0.013)**2 + ((self.y - dust[1]) / 0.012)**2))
            self.paint(density, color, mote * (0.78 - i * 0.045), 0.76, rgb(107, 195, 226))
        age = t - self.pulse_at
        if age < 3.0:
            dx, dy = self.x - self.lantern[0], self.y - self.lantern[1]
            r = np.hypot(dx, dy)
            fade = 1 - smoothstep(1.65, 3.0, age)
            halo = np.exp(-(r / 0.18)**2) * fade
            drift = np.arctan2(dy, dx) - age * 0.85
            sparks = smoothstep(0.976, 1.0, np.cos(drift * 11)) * np.exp(-((r - age * 0.13) / 0.025)**2) * fade
            wick = np.exp(-((dx / 0.026)**2 + (dy / 0.044)**2)) * fade
            self.paint(density, color, np.maximum.reduce((halo * 0.46, sparks, wick)), 0.88,
                       mix(rgb(133, 53, 24), rgb(255, 230, 143), np.maximum(sparks, halo**3)))

        x, y = self.x - self.position[0], self.y - self.position[1]
        tilt = 0.18 * math.sin(t * 1.65) + self.pointer[0] * 0.20
        c, s = math.cos(tilt), math.sin(tilt)
        u, v = x * c + y * s, -x * s + y * c
        flap = 0.29 + 0.71 * (0.5 + 0.5 * math.cos(t * 8.4))**0.66
        bank = 0.10 * math.sin(t * 3.3) + self.pointer[0] * 0.08
        left, right = flap * (1 - bank), flap * (1 + bank)
        self.wing(density, color, u, v, right, 1, True)
        self.wing(density, color, -u, v, left, -1, True)
        self.wing(density, color, u, v, right, 1, False)
        self.wing(density, color, -u, v, left, -1, False)
        body = np.hypot(u / 0.055, (v - 0.031) / 0.235)
        stripes = 0.48 + 0.29 * np.cos(v * 72)
        body_color = mix(rgb(61, 43, 73), rgb(244, 208, 142), stripes)
        self.paint(density, color, 1 - smoothstep(0.85, 1.1, body), 0.75, body_color)
        for side in (-1, 1):
            root = np.array([side * 0.018, -0.15])
            elbow = np.array([side * 0.081, -0.26])
            tip = np.array([side * (0.17 + 0.017 * math.sin(t * 4)), -0.33])
            controls = np.stack((root, elbow, tip)) @ np.array([[c, s], [-s, c]]) + self.position
            for a, b in zip(controls[:-1], controls[1:]):
                self.filament(density, color, *a, *b, 0.014, rgb(203, 160, 115))
        if age < 3.0:
            core = np.exp(-((dx / 0.017)**2 + (dy / 0.030)**2)) * fade
            self.paint(density, color, core, 0.96, rgb(255, 227, 155))
        return density, color


class AuroraHelix(Study):
    TITLE = "Aurorahelix - ASCII"
    COLS, ROWS = 216, 134
    CELL_W, CELL_H = 5, 6
    banner = "[AURORAHELIX] A double helix held by light"
    controls = "Mouse changes viewpoint  |  LMB scatters the helix"

    def __init__(self):
        super().__init__()
        height, rim = np.meshgrid(np.linspace(-1, 1, 372, dtype=np.float32),
                                  np.arange(14, dtype=np.float32) * (math.tau / 14), indexing="ij")
        first, first_normal = self.strand(height, rim, 0)
        second, second_normal = self.strand(height, rim, math.pi)
        bars, bars_normal, self.bar_along = self.connectors()
        self.points = np.concatenate((first, second, bars)).astype(np.float32)
        self.normals = np.concatenate((first_normal, second_normal, bars_normal)).astype(np.float32)
        self.rim = rim.ravel()
        self.ribbon_count = len(first)
        rng = np.random.default_rng(815)
        self.shard = rng.normal(0, 1, self.points.shape).astype(np.float32) * [0.38, 0.25, 0.37]
        self.shard[:, 0] += self.points[:, 0] * 0.85
        self.shard[:, 1] += self.points[:, 1] * 0.17
        self.shard_presence = rng.random(len(self.points))
        self.dust_angle = rng.uniform(0, math.tau, 220)
        self.dust_y = rng.uniform(-0.92, 0.92, 220)
        self.dust_radius = rng.uniform(0.52, 1.24, 220)

    @staticmethod
    def strand(height, rim, phase):
        pitch = math.tau * 1.05
        theta = height * pitch + phase
        c, s = np.cos(theta), np.sin(theta)
        radius = 0.46 + 0.039 * np.cos(height * 3.4)
        slope = radius * pitch
        length = np.hypot(slope, 1)
        radial = np.stack((c, np.zeros_like(c), s), axis=-1)
        across = np.stack((-s, -slope, c), axis=-1) / length[..., None]
        normals = radial * np.cos(rim)[..., None] + across * np.sin(rim)[..., None]
        center = np.stack((c * radius, height, s * radius), axis=-1)
        thickness = 0.045 + 0.007 * np.cos(height * 27)
        return (center + normals * thickness[..., None]).reshape(-1, 3), normals.reshape(-1, 3)

    @staticmethod
    def connectors():
        height, along, angle = np.meshgrid(np.linspace(-0.96, 0.96, 25),
                                           np.linspace(-1, 1, 52),
                                           np.arange(8) * (math.tau / 8), indexing="ij")
        theta = height * math.tau * 1.05
        c, s = np.cos(theta), np.sin(theta)
        radius = 0.46 + 0.039 * np.cos(height * 3.4)
        tube = 0.011 + 0.012 * np.exp(-((np.abs(along) - 0.82) / 0.12)**2)
        tube += 0.008 * np.exp(-(along / 0.15)**2)
        normals = np.stack((-s * np.sin(angle), np.cos(angle), c * np.sin(angle)), axis=-1)
        center = np.stack((along * radius * c, height, along * radius * s), axis=-1)
        return (center + normals * tube[..., None]).reshape(-1, 3), normals.reshape(-1, 3), along.ravel()

    def camera(self, points, yaw, pitch):
        x, y, z = points.T
        c, s = math.cos(yaw), math.sin(yaw)
        x, z = x * c + z * s, z * c - x * s
        c, s = math.cos(pitch), math.sin(pitch)
        return x, y * c + z * s, z * c - y * s

    def project(self, x, y, z):
        zoom = 0.88 / np.maximum(0.74, 1.14 - z * 0.29)
        x, y = (x + y * 0.17) * zoom, y * zoom
        cols = np.rint(x * self.ROWS * self.CELL_H / (2 * self.CELL_W) + self.COLS / 2).astype(int)
        rows = np.rint((y + 1) * self.ROWS / 2).astype(int)
        return rows, cols

    def scatter_dust(self, density, color, yaw, pitch, scatter, cool, warm):
        angle = self.dust_angle - self.time * 0.27
        radius = self.dust_radius + scatter * 0.18
        points = np.column_stack((radius * np.cos(angle), self.dust_y + 0.02 * np.sin(angle * 2),
                                  radius * np.sin(angle)))
        x, y, z = self.camera(points, yaw, pitch)
        rows, cols = self.project(x, y, z)
        on_screen = (rows >= 0) & (rows < self.ROWS) & (cols >= 0) & (cols < self.COLS)
        brightness = 0.18 + smoothstep(-0.9, 0.95, z) * (0.24 + 0.32 * scatter)
        density[rows[on_screen], cols[on_screen]] = brightness[on_screen]
        tint = mix(cool, warm, 0.5 + np.sin(angle) * 0.5) * 0.54
        color[rows[on_screen], cols[on_screen]] = tint[on_screen]

    def render(self):
        density, color = self.backdrop(rgb(4, 8, 24), rgb(42, 68, 129))
        density *= 0.75
        color *= 0.80
        age = self.time - self.pulse_at
        scatter = math.sin(math.pi * age / 2.7)**2 if age < 2.7 else 0.0
        cool, warm = (rgb(108, 244, 157), rgb(254, 167, 77)) if self.alt else (
            rgb(49, 229, 239), rgb(226, 100, 239))
        breath = np.exp(-((self.x + self.y * 0.17) / 0.54)**2 - (self.y / 0.91)**4)
        side_hue = smoothstep(-0.36, 0.38, self.x - self.y * 0.18)
        self.paint(density, color, breath * 0.34, 0.23, mix(cool, warm, side_hue) * 0.16)
        if age < 0.81:
            ellipse = np.hypot(self.x * 0.92, self.y)
            wave = np.exp(-((ellipse - 0.08 - age * 1.44) / 0.043)**2) * (1 - age / 0.81)
            self.paint(density, color, wave * 0.27, 0.48, mix(cool, warm, side_hue) * 0.75)
        points = self.points + scatter * self.shard
        yaw = self.time * 0.77 + self.pointer[0] * 0.61
        pitch = self.pointer[1] * 0.26
        x, y, z = self.camera(points, yaw, pitch)
        rows, cols = self.project(x, y, z)
        self.scatter_dust(density, color, yaw, pitch, scatter, cool, warm)

        nx, ny, nz = self.camera(self.normals, yaw, pitch)
        surface = np.clip(-0.48 * nx - 0.43 * ny + 0.74 * nz, 0, 1)
        front = smoothstep(-0.53, 0.5, z)
        head = self.points[:, 1]
        shine = surface**9
        current = np.sin(head * 13 + self.time * 2.4) * 0.5 + 0.5
        detail = np.sin(self.rim * 5 + head[:self.ribbon_count] * 26) * 0.5 + 0.5
        surface_detail = np.concatenate((detail, detail, np.zeros_like(self.bar_along)))
        colored_light = 0.49 + 0.46 * surface + 0.12 * current + 0.16 * shine + 0.18 * scatter
        shade = 0.53 + 0.34 * surface + 0.14 * surface_detail + 0.09 * scatter
        n = self.ribbon_count
        tint = np.empty_like(self.points)
        tint[:n] = mix(cool, rgb(213, 252, 248), shine[:n] * 0.72)
        tint[n:2*n] = mix(warm, rgb(255, 217, 252), shine[n:2*n] * 0.70)
        bar_color = mix(warm, cool, smoothstep(-0.77, 0.74, self.bar_along))
        midpoint = np.exp(-(self.bar_along / 0.18)**2)
        spark = midpoint * (0.46 + 0.48 * current[2*n:]**3)
        tint[2*n:] = mix(bar_color, rgb(253, 216, 151), 0.18 + spark * 0.79)
        shade[2*n:] *= 0.76 + 0.24 * midpoint

        # Keep the nearest sample in each glyph cell as the two strands cross.
        valid = ((cols >= 0) & (cols < self.COLS) & (rows >= 0) & (rows < self.ROWS)
                 & (self.shard_presence >= scatter * 0.57))
        order = np.argsort(z[valid], kind="stable")
        cells = (rows[valid] * self.COLS + cols[valid])[order]
        cell, frontmost = np.unique(cells[::-1], return_index=True)
        visible = order[::-1][frontmost]
        emissive = np.zeros_like(color)
        light = colored_light * (0.64 + 0.36 * front)
        emissive.reshape(-1, 3)[cell] = tint[valid][visible] * light[valid][visible, None]
        haze = blur(emissive, passes=3)
        halo = np.clip(haze.max(axis=2) * (2.1 + scatter * 0.9), 0, 0.47)
        self.paint(density, color, halo, 0.50, haze * 1.7)
        density.ravel()[cell] = np.clip(shade[valid][visible], 0, 1)
        color.reshape(-1, 3)[cell] = emissive.reshape(-1, 3)[cell]
        return density, color


SCENES = {"rings": Ringfall, "moth": LanternMoth, "helix": AuroraHelix}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Three procedural ASCII studies")
    parser.add_argument("scene", choices=SCENES)
    run(SCENES[parser.parse_args().scene]())

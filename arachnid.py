"""Интерактивный ASCII-паук. Запуск: python arachnid.py."""

import argparse
import io
import math
import tokenize
from pathlib import Path

import numpy as np

from ascii_engine import mix, pygame, rgb, run, smoothstep


HIP_X = np.array([20, 9, -4, -18], dtype=np.float32)
HIP_Y = np.array([14, 19, 20, 18], dtype=np.float32)
KNEE_X = np.array([86, 32, -20, -108], dtype=np.float32)
KNEE_Y = np.array([66, 91, 106, 67], dtype=np.float32)
FOOT_X = np.array([156, 95, -86, -148], dtype=np.float32)
FOOT_Y = np.array([52, 144, 159, 124], dtype=np.float32)
FEMUR = np.tile(np.hypot(KNEE_X - HIP_X, KNEE_Y - HIP_Y), 2)
TIBIA = np.tile(np.hypot(FOOT_X - KNEE_X, FOOT_Y - KNEE_Y), 2)
BEND = np.tile(np.sign((FOOT_X - HIP_X) * (KNEE_Y - HIP_Y)
                       - (FOOT_Y - HIP_Y) * (KNEE_X - HIP_X)), 2)
STEP_GROUPS = ((0, 2, 5, 7), (1, 3, 4, 6))
STEP_TIME = 0.120

BONE = (rgb(35, 38, 40), rgb(97, 105, 113), rgb(218, 210, 192))
CRIMSON = (rgb(44, 13, 19), rgb(138, 69, 72), rgb(238, 199, 175))
PHASE_TIME = {"windup": 0.24, "bite": 0.16, "grip": 0.32, "throw": 0.42, "wrap": 1.65, "pendulum": 1.05}
ATTACKS = {
    "snap": ("bite",),
    "flick": ("bite", "grip", "throw"),
    "cocoon": ("bite", "grip", "throw", "wrap"),
    "pendulum": ("bite", "pendulum"),
}
CAPTURE_PHASES = frozenset(phase for sequence in ATTACKS.values() for phase in sequence)
MAX_DELAY = 10.0
WEB_SIZE = (172, 140)


def build_sounds():
    """Quiet, short synthesized cues. The scene can run without an audio device."""
    spec = pygame.mixer.get_init()
    if spec is None or spec[1] != -16 or spec[2] not in (1, 2):
        return {}
    rate, _, channels = spec
    random = np.random.default_rng(16)
    sounds = {}
    for phase, duration, pitch, noise, volume in (
        ("bite", 0.11, 126, 0.51, 0.19),
        ("throw", 0.23, 92, 0.68, 0.10),
        ("wrap", 0.33, 54, 0.31, 0.065),
        ("pendulum", 0.22, 72, 0.39, 0.08),
    ):
        t = np.arange(round(duration * rate)) / rate
        ripple = np.sin(math.tau * (pitch * t - 0.34 * pitch * t**2 / duration))
        hiss = random.uniform(-1, 1, len(t))
        envelope = np.minimum(t / 0.005, 1) * (1 - t / duration) ** 2.8
        samples = (32767 * volume * envelope * (ripple * (1 - noise) + hiss * noise)).astype(np.int16)
        if channels == 2:
            samples = np.repeat(samples[:, None], 2, axis=1)
        sounds[phase] = pygame.sndarray.make_sound(samples)
    return sounds


def corner_web(tension=0):
    """Draw taut spokes and sagging spiral threads in a small corner tile."""
    surface = pygame.Surface(WEB_SIZE, depth=32)
    center = np.array([92.0 + tension, 61.0 - 0.4 * tension])
    endpoints = np.array([[8, 4], [56, 1], [116, 1], [169, 3], [170, 45],
                          [170, 86], [168, 138], [109, 134], [43, 119], [4, 78]])
    for end in endpoints:
        pygame.draw.aaline(surface, (115, 109, 121), center, end)
    for radius in (0.19, 0.34, 0.52, 0.70, 0.87):
        anchors = center + (endpoints - center) * radius
        for a, b in zip(anchors, np.roll(anchors, -1, axis=0)):
            mid = mix(center, (a + b) * 0.5, 0.88)
            pygame.draw.aalines(surface, (95, 88, 110), False, (a, mid, b))
    for end in endpoints[::2]:
        p = mix(center, end, 0.87)
        pygame.draw.aaline(surface, (163, 148, 159), p, p + (1.7, 0.8))
    return surface


def knees_for(hips, feet, sides, scale=1.0):
    """Place the knees using the two segment lengths and the planted foot."""
    reach = feet - hips
    length = np.maximum(np.linalg.norm(reach, axis=1), 0.01)
    forward = reach / length[:, None]
    perpendicular = forward[:, [1, 0]] * [-1, 1]
    femur, tibia = FEMUR * scale, TIBIA * scale
    distance = np.clip(length, np.abs(femur - tibia) + 1, femur + tibia - 1)
    along = (femur**2 - tibia**2 + distance**2) / (2 * distance)
    height = np.sqrt(np.maximum(0, femur**2 - along**2))
    bend = sides * BEND
    return hips + forward * along[:, None] + perpendicular * (bend * height)[:, None]


class Arachnid:
    TITLE = "Arachnid - ASCII"
    COLS, ROWS = 192, 106
    CELL_W, CELL_H = 4, 6
    RAMP = " .'`:,;~-=+*/|ixvtrszoxkmdw%#@"
    banner = "[ARACHNID] Procedural ASCII / eight legs"

    def __init__(self, size=None, overlay=False, muted=False, min_delay=3.0):
        if size is not None:
            self.COLS = math.ceil(size[0] / self.CELL_W)
            self.ROWS = math.ceil(size[1] / self.CELL_H)
        else:
            self.COLS, self.ROWS = 240, 142
        self.overlay = overlay
        self.muted = muted
        self.min_delay = min_delay
        self.random = np.random.default_rng()
        self.sounds = {}
        self.system_cursor = False
        self.size = np.array([self.COLS * self.CELL_W, self.ROWS * self.CELL_H])
        self.set_corner((self.size[0], 0))
        self.grid_x, self.grid_y = np.meshgrid(
            (np.arange(self.COLS, dtype=np.float32) + 0.5) * self.CELL_W,
            (np.arange(self.ROWS, dtype=np.float32) + 0.5) * self.CELL_H,
        )
        self.sides = np.repeat([-1, 1], 4)
        self.hips = np.column_stack((np.tile(HIP_X, 2), np.tile(HIP_Y, 2) * self.sides))
        self.stance = np.column_stack((np.tile(FOOT_X, 2), np.tile(FOOT_Y, 2) * self.sides))
        rng = np.random.default_rng(413)
        self.grain = rng.random(self.grid_x.shape, dtype=np.float32)
        self.dust = (rng.random(self.grid_x.shape, dtype=np.float32) > 0.989) * self.grain
        self.render_cols = min(self.COLS, 128) if self.overlay else self.COLS
        self.render_rows = min(self.ROWS, 86) if self.overlay else self.ROWS
        self.crimson = False
        self.demo = False
        self.reset()

    def reset(self):
        self.position = self.size * np.array([0.48, 0.54])
        self.angle = -1.02
        self.velocity = np.zeros(2)
        self.feet = self.position + self.stance @ self.rotation()
        self.lift = np.zeros(8)
        self.group = 0
        self.swing = STEP_TIME
        self.time = 0.0
        self.paused = False
        self.lunge = 0.0
        self.glitch = 0.0
        self.phase = "hunt"
        self.phase_time = 0.0
        self.cooldown = self.attack_delay()
        self.attack = None
        self.attack_index = 0
        self.attacks_before_rest = int(self.random.integers(2, 4))
        self.home_state = "roam"
        self.scale = 1.0
        self.rest_age = 0.0
        self.cursor_idle = 0.0
        self.last_cursor = None
        self.idle_anchor = None
        self.wake_anchor = None
        self.recoil = 0.0
        self.recoil_ready = 0.0
        self.recoil_target = self.position.copy()
        self.web_pulse = 0.0
        self.cursor_near_web = False
        self.system_cursor = False
        self.prey = self.position.copy()
        self.throw_from = self.position.copy()
        self.throw_to = self.position.copy()

    def setup(self, renderer):
        self.code = None if self.overlay else self.code_background(renderer.size)
        self.web_frames = {bend: corner_web(bend) for bend in range(-3, 4)}
        if not self.overlay:
            self.window_backgrounds = {
                bend: self.background_with_web(renderer.size, surface) for bend, surface in self.web_frames.items()
            }
        if not self.muted:
            self.sounds = build_sounds()

    def set_corner(self, top_right):
        self.web_origin = np.maximum(0, np.rint(top_right - np.array([WEB_SIZE[0], -4]))).astype(int)
        self.home = self.web_origin + np.array([92.0, 61.0])

    def background_with_web(self, size, web):
        background = pygame.Surface(size)
        clear = background.copy()
        background.blit(self.code, (0, 0))
        for surface in (clear, background):
            surface.blit(web, self.web_origin, special_flags=pygame.BLEND_RGB_ADD)
        return clear, background

    def web_bend(self):
        return round(self.web_pulse * 3 * math.sin(self.time * 29))

    def attack_delay(self):
        return self.random.uniform(self.min_delay, MAX_DELAY)

    @staticmethod
    def code_background(size):
        """Render a syntax-colored excerpt of this scene's own source once."""
        surface = pygame.Surface(size)
        font = pygame.font.SysFont("consolas,dejavusansmono,monospace", 14)
        heading = pygame.font.SysFont("consolas,dejavusansmono,monospace", 16, bold=True)
        source = Path(__file__).read_text(encoding="utf-8")
        lines = source.splitlines()
        first = next(i for i, line in enumerate(lines, 1) if line.startswith("HIP_X"))
        cell = font.size("M")[0]
        pygame.draw.line(surface, (45, 16, 24), (25, 50), (size[0] - 25, 50))
        pygame.draw.line(surface, (33, 13, 19), (61, 64), (61, size[1] - 32))
        surface.blit(heading.render("arachnid.py", True, (133, 83, 91)), (25, 21))
        surface.blit(font.render("PYTHON  /  CURSOR TRACKING", True, (98, 56, 68)), (size[0] - 260, 23))
        for i in range(45):
            number = font.render(f"{first + i:02d}", True, (62, 33, 43))
            surface.blit(number, (33, 63 + i * 16))
        colors = {
            tokenize.NAME: (91, 65, 75),
            tokenize.OP: (75, 43, 52),
            tokenize.NUMBER: (125, 62, 73),
            tokenize.STRING: (100, 63, 55),
            tokenize.COMMENT: (83, 62, 69),
        }
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            row, col = token.start
            if row >= first + 45:
                break
            if row >= first and token.type in colors:
                text = font.render(token.string, True, colors[token.type])
                surface.blit(text, (76 + col * cell, 63 + (row - first) * 16))
        return surface

    def rotation(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.array([[c, s], [-s, c]])

    def on_key(self, key):
        if key == pygame.K_1:
            self.crimson = False
        elif key == pygame.K_2:
            self.crimson = True
        elif key == pygame.K_c:
            self.crimson = not self.crimson
        elif key == pygame.K_d:
            self.demo = not self.demo
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_g:
            self.glitch = 0.80
        elif key == pygame.K_m:
            self.muted = not self.muted
            if not self.muted and not self.sounds:
                self.sounds = build_sounds()
            elif self.muted:
                for sound in self.sounds.values():
                    sound.stop()
        elif key == pygame.K_r:
            self.reset()

    def on_click(self, mouse):
        self.lunge = 0.45
        if self.home_state == "rest":
            self.wake_anchor = np.asarray(mouse) - [60, 0]

    def set_phase(self, phase):
        self.phase = phase
        self.phase_time = 0.0
        sound = self.sounds.get(phase)
        if sound is not None and not self.muted:
            sound.play()
        if phase == "hunt":
            self.cooldown = self.attack_delay()
        elif phase == "throw":
            self.throw_from = self.prey.copy()
            forward, side = self.rotation()
            direction = self.random.choice((-1, 1))
            self.throw_to = np.clip(self.prey + forward * 128 + side * direction * 92,
                                    [26, 34], self.size - [26, 34])
        elif phase == "pendulum":
            self.throw_from = self.prey.copy()

    def fight(self, dt, cursor):
        self.phase_time += dt
        mouth = self.position + self.rotation()[0] * 44
        reach = np.linalg.norm(cursor - mouth)
        if self.phase == "hunt":
            if self.cooldown == 0 and reach < 33:
                self.set_phase("windup")
        elif self.phase == "windup":
            if reach > 82 or self.phase_time > 0.62:
                self.set_phase("hunt")
            elif self.phase_time >= PHASE_TIME["windup"] and reach < 36:
                self.prey = cursor.copy()
                choices = [name for name in ATTACKS if name != self.attack]
                self.attack = self.random.choice(choices)
                self.attack_index = 0
                self.attacks_before_rest -= 1
                self.set_phase("bite")
        elif self.phase_time >= PHASE_TIME[self.phase]:
            self.attack_index += 1
            sequence = ATTACKS[self.attack]
            self.set_phase(sequence[self.attack_index] if self.attack_index < len(sequence) else "hunt")

        if self.phase in ("bite", "grip"):
            forward, side = self.rotation()
            shake = side * math.sin(self.phase_time * 68) * 5
            if self.attack == "snap":
                jab = math.sin(math.pi / 2 * self.phase_time / PHASE_TIME["bite"])
                self.prey = mouth + (7 + 34 * jab**3) * forward + shake
            else:
                self.prey = mix(self.prey, mouth + shake, 1 - math.exp(-dt * 22))
        elif self.phase == "throw":
            progress = self.phase_time / PHASE_TIME["throw"]
            self.prey = mix(self.throw_from, self.throw_to, smoothstep(0, 1, progress))
            self.prey[1] -= 40 * math.sin(math.pi * progress)
        elif self.phase == "wrap":
            # Wind the loose thread in while the cocoon twists and settles.
            strand = self.throw_to - self.throw_from
            length = max(1.0, np.linalg.norm(strand))
            direction = strand / length
            tangent = direction[::-1] * [-1, 1]
            pull = min(36, length * 0.46) * smoothstep(0.08, 0.89, self.phase_time)
            twist = 10 * math.sin(self.phase_time * 23) * (1 - smoothstep(0.2, 1.28, self.phase_time))
            self.prey = self.throw_to - direction * pull + tangent * twist
        elif self.phase == "pendulum":
            t = self.phase_time / PHASE_TIME["pendulum"]
            forward, side = self.rotation()
            swing = math.sin(math.tau * t * 1.65) * math.sin(math.pi * t)
            arc = forward * (75 * math.sin(math.pi * t)) + side * (91 * swing)
            self.prey = self.throw_from + arc + forward * (47 * smoothstep(0.62, 1, t))

    def observe_cursor(self, cursor, dt):
        if self.last_cursor is None:
            self.last_cursor = cursor.copy()
            self.idle_anchor = cursor.copy()
        delta = np.linalg.norm(cursor - self.last_cursor)
        self.last_cursor = cursor.copy()
        self.web_pulse = max(0, self.web_pulse - dt * 1.8)
        if self.phase in CAPTURE_PHASES:
            # Scripted cursor motion during an attack is not user activity.
            self.idle_anchor = cursor.copy()
            return
        near_web = np.linalg.norm(cursor - self.home) < 100
        if near_web and (not self.cursor_near_web or delta > 18):
            self.web_pulse = 1.0
        self.cursor_near_web = near_web
        if np.linalg.norm(cursor - self.idle_anchor) > 7:
            self.idle_anchor = cursor.copy()
            self.cursor_idle = 0.0
        else:
            self.cursor_idle += dt

        distance = np.linalg.norm(cursor - self.position)
        if (self.home_state == "roam" and self.phase == "hunt" and self.recoil_ready == 0
                and 25 < distance < 145 and delta > max(18, dt * 660)):
            self.recoil = 0.28
            self.recoil_ready = 1.1
            self.recoil_target = self.position - (cursor - self.position) / distance * 98

    def home_target(self, cursor, dt):
        if self.home_state == "roam" and self.phase == "hunt":
            if self.cursor_idle > 11 or self.attacks_before_rest <= 0:
                self.home_state = "retreat"
        desired_scale = 1.0 if self.home_state == "roam" else 0.45
        self.scale += (desired_scale - self.scale) * (1 - math.exp(-dt * 5))
        if self.home_state == "retreat":
            if np.linalg.norm(self.position - self.home) < 8:
                self.home_state = "rest"
                self.rest_age = 0.0
                self.wake_anchor = cursor.copy()
                self.web_pulse = 1.0
            return self.home if self.scale < 0.81 else self.position
        if self.home_state == "rest":
            self.rest_age += dt
            if self.rest_age >= 2.5 and np.linalg.norm(cursor - self.wake_anchor) > 46:
                self.home_state = "roam"
                self.attacks_before_rest = int(self.random.integers(2, 4))
                self.cooldown = self.attack_delay()
                self.cursor_idle = 0.0
                self.web_pulse = 1.0
            return self.position
        return None

    def move(self, dt, mouse):
        self.time += dt
        self.lunge = max(0, self.lunge - dt)
        self.cooldown = max(0, self.cooldown - dt)
        self.recoil = max(0, self.recoil - dt)
        self.recoil_ready = max(0, self.recoil_ready - dt)
        self.glitch = max(0, self.glitch - dt * 2.8)
        if self.demo:
            mouse = self.size * (0.50 + np.array([
                0.21 * math.sin(self.time * 0.86),
                0.19 * math.cos(self.time * 1.24),
            ]))
        target = np.asarray(mouse, dtype=float)
        self.observe_cursor(target, dt)
        resting_target = self.home_target(target, dt)
        if resting_target is None and self.recoil == 0:
            self.fight(dt, target)
        if resting_target is not None:
            target = resting_target
        elif self.recoil > 0:
            target = self.recoil_target
        elif self.phase in ("bite", "grip", "pendulum"):
            target = self.position.copy()
        elif self.phase in ("throw", "wrap"):
            target = self.throw_to
        offset = target - self.position
        distance = np.linalg.norm(offset)
        turn = 0.0
        facing = self.home - self.position if self.home_state == "retreat" else offset
        if self.home_state == "rest":
            facing = np.array([-1.0, 0.75]) * 90
        elif self.recoil > 0:
            facing = -offset
        if np.linalg.norm(facing) > 13:
            desired_angle = math.atan2(facing[1], facing[0])
            turn = (desired_angle - self.angle + math.pi) % math.tau - math.pi
            self.angle += np.clip(turn, -dt * 5.2, dt * 5.2)
        speed = min(max(0, distance - 43) * 5.2, 285 + self.lunge * 520)
        speed *= 1 - 0.58 * smoothstep(0.35, 1.8, abs(turn))
        if self.phase == "windup":
            speed *= 0.45
        elif self.phase in ("throw", "wrap"):
            speed *= 0.22
        if self.home_state == "retreat":
            speed = min(distance * 5.2, 235)
        elif self.recoil > 0:
            speed = min(distance * 7.3, 380)
        wanted = offset * (speed / max(distance, 1))
        self.velocity += (wanted - self.velocity) * (1 - math.exp(-dt * 9))
        self.position = np.clip(self.position + self.velocity * dt, [30, 30], self.size - 30)
        self.step(dt)

    def step(self, dt):
        desired = self.position + self.stance @ self.rotation() * self.scale
        if self.swing >= STEP_TIME:
            errors = np.linalg.norm(desired - self.feet, axis=1)
            indices = list(STEP_GROUPS[self.group])
            if errors[indices].max() < 22 * self.scale:
                other = list(STEP_GROUPS[1 - self.group])
                if errors[other].max() < 22 * self.scale:
                    return
                self.group = 1 - self.group
                indices = other
            self.swing = 0.0
            self.step_origin = self.feet[indices].copy()
            self.step_target = desired[indices] + self.velocity * 0.115
        indices = list(STEP_GROUPS[self.group])
        self.swing = min(self.swing + dt, STEP_TIME)
        phase = self.swing / STEP_TIME
        self.feet[indices] = mix(self.step_origin, self.step_target, smoothstep(0, 1, phase))
        self.lift[indices] = math.sin(phase * math.pi) * 18 * self.scale
        if self.swing >= STEP_TIME:
            self.group = 1 - self.group

    def stroke(self, a, b, widths, strength=1.0, field=None):
        """Shade a tapered leg segment using the distance to its centerline."""
        margin = max(widths) * 2.3 + 2
        low = np.floor((np.minimum(a, b) - margin) / [self.CELL_W, self.CELL_H]).astype(int)
        high = np.ceil((np.maximum(a, b) + margin) / [self.CELL_W, self.CELL_H]).astype(int)
        x0, y0 = np.clip(low - self.render_origin, 0, [self.render_cols, self.render_rows])
        x1, y1 = np.clip(high - self.render_origin, 0, [self.render_cols, self.render_rows])
        tile = np.s_[y0:y1, x0:x1]
        dx, dy = b - a
        length = max(math.hypot(dx, dy), 0.01)
        x, y = self.x[tile] - a[0], self.y[tile] - a[1]
        t = np.clip((x * dx + y * dy) / length**2, 0, 1)
        d = np.hypot(x - t * dx, y - t * dy) / (widths[0] + (widths[1] - widths[0]) * t)
        side = (x * dy - y * dx) / length
        light = (1 - smoothstep(0.10, 1.30, d)) * (0.92 + 0.08 * np.cos(t * 24))
        light *= strength * (0.66 + 0.34 * np.exp(-((side - 1.5) / max(1.8, widths[0] * 0.55)) ** 2))
        field = self.light if field is None else field
        np.maximum(field[tile], light, out=field[tile])

    def body(self, u, v):
        breathe = 1 + 0.027 * math.sin(self.time * 2.8)
        belly_width = breathe * (18 + 14 * np.exp(-((u + 56) / 26) ** 2))
        abdomen = ((u + 47) / 39) ** 2 + (v / belly_width) ** 2
        chest = ((u - 7) / 26) ** 2 + (v / (19 + 3 * np.cos(u / 16))) ** 2
        head = ((u - 27) / 14) ** 2 + (v / 13) ** 2
        waist = ((u + 16) / 14) ** 2 + (v / 10) ** 2
        form = np.minimum.reduce((abdomen, chest, head, waist))
        coverage = 1 - smoothstep(0.83, 1.18, form)
        shell = np.sqrt(np.maximum(0, 1 - form))
        rim = np.exp(-((form - 0.72) / 0.23) ** 2)
        seams = smoothstep(-0.1, 0.92, np.cos((u + 0.038 * v**2) * 0.43))
        plates = 0.54 + 0.33 * np.tanh((3 - v) / 11) + 0.28 * seams
        shading = coverage * (0.21 + 0.56 * shell * plates + 0.43 * rim)
        np.maximum(self.light, shading, out=self.light)
        red_brush = (smoothstep(4, 9, np.abs(v)) * (1 - smoothstep(10, 18, np.abs(v)))
                     * seams * (1 - smoothstep(0.25, 0.75, abdomen)) * 0.54)
        return coverage, red_brush

    def effects(self):
        threads = np.zeros_like(self.x)
        marks = np.zeros_like(self.x)
        if self.phase not in CAPTURE_PHASES:
            return threads, marks

        x, y = self.prey
        start = self.prey
        if not self.system_cursor:
            shape = np.array([[0, 0], [1, 18], [6, 14], [10, 22], [13, 20], [9, 12], [17, 12], [0, 0]])
            pointer = shape + start
            fade = 1.0
            if self.phase == "wrap":
                fade = 1 - 0.68 * smoothstep(0.1, 0.55, self.phase_time)
                fade *= 1 - smoothstep(1.23, PHASE_TIME["wrap"], self.phase_time)
            for a, b in zip(pointer[:-1], pointer[1:]):
                self.stroke(a, b, (2.7, 2.1), fade, field=threads)

        if self.phase == "bite":
            hit = 1 - smoothstep(0, PHASE_TIME["bite"], self.phase_time)
            for i in range(9):
                angle = i * math.tau / 9
                direction = np.array([math.cos(angle), math.sin(angle)])
                self.stroke(start + direction * 13, start + direction * (20 + 20 * (1 - hit)),
                            (3.4, 1.4), hit, field=marks)
        elif self.phase == "throw":
            progress = self.phase_time / PHASE_TIME["throw"]
            trail = mix(self.throw_from, self.prey, 0.83)
            self.stroke(trail, self.prey, (1.8, 3.2), 0.48 + 0.34 * progress, field=threads)
        elif self.phase == "pendulum":
            anchor = self.position + self.rotation()[0] * 38
            curve = (anchor + start) * 0.5 + np.array([0, 9.0])
            self.stroke(anchor, curve, (2.0, 2.8), 0.53, field=threads)
            self.stroke(curve, start, (2.8, 3.8), 0.77, field=threads)
        elif self.phase == "wrap":
            progress = smoothstep(0, 0.37, self.phase_time)
            fade = 1 - smoothstep(1.23, PHASE_TIME["wrap"], self.phase_time)
            delta_x, delta_y = self.x - x - 5, self.y - y - 10
            tilt_x = delta_x + 0.27 * delta_y
            shell = np.hypot(tilt_x / 20, delta_y / 31)
            strands = np.maximum(0, np.cos((delta_y + 0.32 * delta_x) * 1.32
                                          + np.sin(0.32 * delta_x))) ** 0.7
            weave = np.maximum(strands, 0.55 * np.maximum(0, np.sin(delta_y * 0.99 - delta_x)) ** 2)
            silk = (1 - smoothstep(0.87, 1.06, shell)) * (0.27 + 0.73 * weave)
            wrapping = smoothstep(-4, 5, progress * 71 - 35 - delta_y)
            threads = np.maximum(threads, silk * wrapping * fade)
            self.stroke(self.position + self.rotation()[0] * 34, start, (2.0, 2.8),
                        0.38 * fade, field=threads)
        return threads, marks

    def update(self, dt, mouse, mouse_down):
        self.advance(dt, mouse)
        return self.render()

    def advance(self, dt, mouse):
        if not self.paused:
            self.move(dt, mouse)

    def render(self):
        center = self.position
        if self.phase in ("throw", "wrap", "pendulum"):
            center = mix(center, self.prey, 0.24)
        center_cell = np.floor(center / [self.CELL_W, self.CELL_H]).astype(int)
        half = np.array([self.render_cols, self.render_rows]) // 2
        limits = [self.COLS - self.render_cols, self.ROWS - self.render_rows]
        self.render_origin = np.clip(center_cell - half, 0, limits)
        col, row = self.render_origin
        region = np.s_[row:row + self.render_rows, col:col + self.render_cols]
        self.x, self.y = self.grid_x[region], self.grid_y[region]
        rotation = self.rotation()
        x, y = self.x - self.position[0], self.y - self.position[1]
        u = (x * rotation[0, 0] + y * rotation[0, 1]) / self.scale
        v = (x * rotation[1, 0] + y * rotation[1, 1]) / self.scale
        self.light = np.zeros_like(self.x)
        hips = self.position + self.hips @ rotation * self.scale
        feet = self.feet - np.column_stack((self.lift * 0.12, self.lift * 0.68))
        grip = 0.0
        if self.phase == "windup":
            grip = 0.63 * smoothstep(0, PHASE_TIME["windup"], self.phase_time)
        elif self.phase in ("bite", "grip"):
            grip = 0.85
        elif self.phase == "throw":
            grip = 0.85 * (1 - smoothstep(0, 0.18, self.phase_time))
        elif self.phase == "pendulum":
            grip = 0.46 + 0.16 * math.sin(self.phase_time * 15)
        elif self.home_state == "rest":
            # Briefly lift and rub the front feet while sitting in the web.
            grip = 0.48 * max(0, math.cos(self.rest_age * 2.2)) ** 8
        reach = self.position + np.array([[77, -16], [77, 16]]) @ rotation * self.scale
        feet[[0, 4]] = mix(feet[[0, 4]], reach, grip)
        knees = knees_for(hips, feet, self.sides, self.scale)
        thickness = max(0.67, self.scale)
        for i, (hip, knee, foot) in enumerate(zip(hips, knees, feet)):
            ankle = mix(knee, foot, 0.78) + rotation[1] * (6 * self.sides[i] * self.scale)
            self.stroke(hip, knee, (8.5 * thickness, 5.6 * thickness), 0.87)
            self.stroke(knee, ankle, (6.1 * thickness, 2.9 * thickness), 0.94)
            self.stroke(ankle, foot, (3.2 * thickness, 1.8 * thickness), 0.78)
            # Knuckles catch a little light and make the bends readable.
            self.stroke(knee, knee, (6.6 * thickness, 6.6 * thickness), 0.79)
        for side in (-1, 1):
            spread = (17 + (9 if self.phase == "windup" else -7 * grip)) * side
            mouth = self.position + np.array([[30, 8 * side], [46, spread], [52, 3 * side]]) @ rotation * self.scale
            self.stroke(mouth[0], mouth[1], (6.0 * thickness, 4.0 * thickness), 0.80)
            self.stroke(mouth[1], mouth[2], (4.0 * thickness, 2.1 * thickness), 0.94)
        coverage, markings = self.body(u, v)
        threads, sparks = self.effects()
        density = self.light * (0.79 + self.grain[region] * 0.29)
        if not self.overlay:
            around = np.exp(-((u / 207) ** 2 + (v / 235) ** 2))
            density = np.maximum(density, self.dust[region] * around * 0.37)
        shadow, mid, highlight = CRIMSON if self.crimson else BONE
        color = mix(shadow, mid, smoothstep(0.08, 0.52, self.light))
        color = mix(color, highlight, smoothstep(0.44, 0.82, self.light))
        color = mix(color, rgb(149, 17, 30), markings)
        eyes = np.zeros_like(self.x)
        for longitudinal, lateral, radius, brightness in ((33, 5, 3.4, 1), (28, 10, 2.5, 0.78),
                                                          (21, 12, 2.1, 0.64)):
            eye = np.exp(-((u - longitudinal)**2 + (np.abs(v) - lateral)**2) / radius**2)
            np.maximum(eyes, eye * brightness, out=eyes)
        if self.home_state == "rest":
            eyes *= 0.62 + 0.26 * math.cos(self.rest_age * 1.4) + self.web_pulse * 0.28
        density = np.maximum.reduce((density, eyes * 1.38, threads, sparks))
        color = mix(color, rgb(255, 30, 48), np.minimum(1, eyes * 2.8))
        color = mix(color, rgb(224, 214, 188), smoothstep(0.015, 0.42, threads))
        color = mix(color, rgb(255, 62, 49), smoothstep(0.01, 0.48, sparks))
        self.opacity = np.maximum.reduce((coverage * 0.79,
                                          smoothstep(0.02, 0.57, self.light) * 0.73,
                                          threads * 0.71))
        return dict(dens=density, color=color, glow=0.12 if self.crimson else 0.085,
                    chroma=0.075 if self.crimson else 0.024, glitch=self.glitch,
                    glitch_seed=int(self.time * 30), scanlines=not self.overlay,
                    background=None if self.overlay else self.window_backgrounds[self.web_bend()][self.crimson])

    def hud(self, fps, screen_pos):
        mode = "CRIMSON" if self.crimson else "BONE"
        motion = "PAUSED" if self.paused else ("DEMO" if self.demo else "CURSOR")
        status = self.home_state if self.home_state != "roam" else self.phase
        if self.phase in CAPTURE_PHASES:
            status = f"{self.attack}/{status}"
        return [
            f"[{mode}] {motion} / {status.upper()}  |  {fps:4.1f} FPS  |  x={screen_pos[0]} y={screen_pos[1]}",
            "1/2 or C palette  |  D demo  |  M mute  |  LMB lunge  |  Space pause  |  Esc exit",
        ]


if __name__ == "__main__":
    from arachnid_overlay import run_overlay

    parser = argparse.ArgumentParser(description="Procedural ASCII spider for the Windows desktop")
    parser.add_argument("--window", action="store_true", help="use a regular Pygame window")
    parser.add_argument("--mute", action="store_true", help="start without sound effects")
    parser.add_argument("--visual-only", action="store_true", help="animate a copy of the pointer")
    parser.add_argument("--min-delay", type=float, default=3.0, metavar="SECONDS",
                        help="minimum time between attacks, up to 10 seconds (default: 3)")
    args = parser.parse_args()
    if not 0 <= args.min_delay <= MAX_DELAY:
        parser.error("--min-delay must be between 0 and 10 seconds")
    if args.window:
        run(Arachnid(muted=args.mute, min_delay=args.min_delay))
    else:
        try:
            run_overlay(lambda **kwargs: Arachnid(muted=args.mute, min_delay=args.min_delay, **kwargs),
                        capture_cursor=not args.visual_only)
        except KeyboardInterrupt:
            pass
        except OSError as error:
            parser.exit(1, f"Arachnid: {error}\n")

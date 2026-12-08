"""Прозрачное окно рабочего стола и глобальный хоткей Windows."""

import ctypes as ct
from ctypes import wintypes as w
import sys
import time

import numpy as np

from ascii_engine import GlyphRenderer, pygame


EXIT_HOTKEY = 1
EXIT_KEYS = ((0x7B, "Ctrl+Alt+F12"), (0x7A, "Ctrl+Alt+F11"))
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
WH_MOUSE_LL = 14
MOUSE_INPUT = 0
MOUSEEVENTF_MOVE_ABSOLUTE_VIRTUAL = 0x8000 | 0x4000 | 0x0001
CURSOR_MOVE_TAG = 0x41524143
MAX_CAPTURE_SECONDS = 3.0
MOUSE_BUTTONS = (0x01, 0x02, 0x04, 0x05, 0x06)
MouseProcedure = ct.WINFUNCTYPE(ct.c_ssize_t, ct.c_int, w.WPARAM, w.LPARAM)


class MouseEvent(ct.Structure):
    _fields_ = [
        ("point", w.POINT), ("data", w.DWORD), ("flags", w.DWORD),
        ("timestamp", w.DWORD), ("extra_info", w.WPARAM),
    ]


class MouseInput(ct.Structure):
    _fields_ = [
        ("x", w.LONG), ("y", w.LONG), ("data", w.DWORD), ("flags", w.DWORD),
        ("timestamp", w.DWORD), ("extra_info", w.WPARAM),
    ]


class Input(ct.Structure):
    # MOUSEINPUT is the largest member of the Win32 INPUT union.
    _fields_ = [("kind", w.DWORD), ("mouse", MouseInput)]


class BitmapInfo(ct.Structure):
    _fields_ = [
        ("header_size", w.DWORD), ("width", w.LONG), ("height", w.LONG),
        ("planes", w.WORD), ("bit_count", w.WORD), ("compression", w.DWORD),
        ("image_size", w.DWORD), ("x_pixels_per_meter", w.LONG),
        ("y_pixels_per_meter", w.LONG), ("colors_used", w.DWORD),
        ("colors_important", w.DWORD),
    ]


class BlendFunction(ct.Structure):
    _fields_ = [
        ("operation", w.BYTE), ("flags", w.BYTE),
        ("constant_alpha", w.BYTE), ("alpha_format", w.BYTE),
    ]


def bind(dll, name, result, *arguments):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = arguments
    return function


class CursorCapture:
    """Temporarily discard mouse input and drive the actual Windows pointer."""

    def __init__(self, overlay):
        user = overlay.user
        self.overlay = overlay
        self.get_key = bind(user, "GetAsyncKeyState", w.SHORT, ct.c_int)
        self.install = bind(user, "SetWindowsHookExW", w.HANDLE, ct.c_int, MouseProcedure,
                            w.HINSTANCE, w.DWORD)
        self.uninstall = bind(user, "UnhookWindowsHookEx", w.BOOL, w.HANDLE)
        self.next_hook = bind(user, "CallNextHookEx", ct.c_ssize_t, w.HANDLE, ct.c_int,
                              w.WPARAM, w.LPARAM)
        self.send = bind(user, "SendInput", w.UINT, w.UINT, ct.POINTER(Input), ct.c_int)
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.module = bind(kernel, "GetModuleHandleW", w.HMODULE, w.LPCWSTR)(None)
        self.callback = MouseProcedure(self.filter_mouse)
        self.hook = None
        self.deadline = 0.0
        self.last_position = None

    def filter_mouse(self, code, message, data):
        if code == 0 and time.monotonic() < self.deadline:
            event = MouseEvent.from_address(data)
            injected = event.flags & 0x01
            if not (injected and message == 0x0200 and event.extra_info == CURSOR_MOVE_TAG):
                return 1
        return self.next_hook(None, code, message, data)

    def start(self):
        if self.hook or any(self.get_key(button) & 0x8000 for button in MOUSE_BUTTONS):
            return False
        self.deadline = time.monotonic() + MAX_CAPTURE_SECONDS
        self.hook = self.install(WH_MOUSE_LL, self.callback, self.module, 0)
        if not self.hook:
            self.deadline = 0.0
        return bool(self.hook)

    def stop(self):
        # Flip the gate first, even if Windows already removed the hook.
        self.deadline = 0.0
        if self.hook:
            self.uninstall(self.hook)
            self.hook = None
        self.last_position = None

    def move(self, position):
        if not self.hook or time.monotonic() >= self.deadline:
            return False
        x, y = (round(value) for value in position)
        width, height = self.overlay.width, self.overlay.height
        x, y = max(0, min(width - 1, x)), max(0, min(height - 1, y))
        if (x, y) == self.last_position:
            return True
        dx = ((2 * x + 1) * 65536) // (2 * width)
        dy = ((2 * y + 1) * 65536) // (2 * height)
        motion = Input(MOUSE_INPUT, MouseInput(dx, dy, 0, MOUSEEVENTF_MOVE_ABSOLUTE_VIRTUAL,
                                              0, CURSOR_MOVE_TAG))
        if self.send(1, ct.byref(motion), ct.sizeof(motion)) != 1:
            return False
        self.last_position = (x, y)
        return True


class DesktopOverlay:
    def __init__(self):
        user = self.user = ct.WinDLL("user32", use_last_error=True)
        gdi = ct.WinDLL("gdi32", use_last_error=True)
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        try:
            dpi_context = bind(user, "SetProcessDpiAwarenessContext", w.BOOL, ct.c_void_p)
            dpi_context(ct.c_void_p(-4))
        except AttributeError:
            user.SetProcessDPIAware()

        self.register = bind(user, "RegisterHotKey", w.BOOL, w.HWND, ct.c_int, w.UINT, w.UINT)
        self.unregister = bind(user, "UnregisterHotKey", w.BOOL, w.HWND, ct.c_int)
        self.create_mutex = bind(kernel, "CreateMutexW", w.HANDLE, ct.c_void_p, w.BOOL, w.LPCWSTR)
        self.close_handle = bind(kernel, "CloseHandle", w.BOOL, w.HANDLE)
        self.find_window = bind(user, "FindWindowW", w.HWND, w.LPCWSTR, w.LPCWSTR)
        self.peek = bind(user, "PeekMessageW", w.BOOL, ct.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT)
        self.dispatch = bind(user, "DispatchMessageW", ct.c_ssize_t, ct.POINTER(w.MSG))
        self.cursor = bind(user, "GetCursorPos", w.BOOL, ct.POINTER(w.POINT))
        self.destroy = bind(user, "DestroyWindow", w.BOOL, w.HWND)
        self.show = bind(user, "ShowWindow", w.BOOL, w.HWND, ct.c_int)
        self.present = bind(
            user, "UpdateLayeredWindow", w.BOOL, w.HWND, w.HDC, ct.POINTER(w.POINT),
            ct.POINTER(w.SIZE), w.HDC, ct.POINTER(w.POINT), w.DWORD,
            ct.POINTER(BlendFunction), w.DWORD,
        )
        self.delete_dc = bind(gdi, "DeleteDC", w.BOOL, w.HDC)
        self.delete_object = bind(gdi, "DeleteObject", w.BOOL, w.HANDLE)
        self.select = bind(gdi, "SelectObject", w.HANDLE, w.HDC, w.HANDLE)
        self.create_dc = bind(gdi, "CreateCompatibleDC", w.HDC, w.HDC)
        self.create_bitmap = bind(gdi, "CreateDIBSection", w.HBITMAP, w.HDC,
                                  ct.POINTER(BitmapInfo), w.UINT, ct.POINTER(ct.c_void_p),
                                  w.HANDLE, w.DWORD)
        self.create_window = bind(
            user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, w.HWND, w.HMENU, w.HINSTANCE, ct.c_void_p,
        )
        self.window = self.dc = self.bitmap = self.previous_bitmap = None
        self.hotkey = False
        self.exit_keys = ""
        self.mutex = None
        self.message = w.MSG()
        self.point = w.POINT()
        self.origin = w.POINT(user.GetSystemMetrics(76), user.GetSystemMetrics(77))
        self.width, self.height = user.GetSystemMetrics(78), user.GetSystemMetrics(79)
        self.size = w.SIZE(self.width, self.height)
        self.source = w.POINT(0, 0)
        self.blend = BlendFunction(0, 0, 255, 1)
        self.capture = None

    def __enter__(self):
        try:
            ct.set_last_error(0)
            self.mutex = self.create_mutex(None, False, "Local\\ASCIIRequiem.ArachnidOverlay")
            if not self.mutex:
                raise ct.WinError(ct.get_last_error())
            if ct.get_last_error() == 183 or self.find_window("Static", "Arachnid Overlay"):
                raise OSError("Arachnid Overlay is already running.")

            # Register a thread hotkey before creating a visible window.
            for key, label in EXIT_KEYS:
                self.hotkey = self.register(None, EXIT_HOTKEY, 0x4000 | 0x0001 | 0x0002, key)
                if self.hotkey:
                    self.exit_keys = label
                    break
                if ct.get_last_error() != 1409:
                    raise ct.WinError(ct.get_last_error())
            else:
                raise OSError("Ctrl+Alt+F12 and Ctrl+Alt+F11 are in use. Use --window to open the scene.")

            layered, transparent, topmost = 0x80000, 0x20, 0x08
            no_activate, tool_window = 0x08000000, 0x80
            self.window = self.create_window(
                layered | transparent | topmost | no_activate | tool_window,
                "Static", "Arachnid Overlay", 0x80000000,
                self.origin.x, self.origin.y, self.width, self.height, None, None, None, None,
            )
            if not self.window:
                raise ct.WinError(ct.get_last_error())
            self.dc = self.create_dc(None)
            if not self.dc:
                raise ct.WinError(ct.get_last_error())
            info = BitmapInfo(ct.sizeof(BitmapInfo), self.width, -self.height, 1, 32)
            pointer = ct.c_void_p()
            self.bitmap = self.create_bitmap(self.dc, ct.byref(info), 0, ct.byref(pointer), None, 0)
            if not self.bitmap:
                raise ct.WinError(ct.get_last_error())
            self.previous_bitmap = self.select(self.dc, self.bitmap)
            if not self.previous_bitmap:
                raise ct.WinError(ct.get_last_error())
            memory = (ct.c_uint8 * (self.width * self.height * 4)).from_address(pointer.value)
            self.pixels = np.ctypeslib.as_array(memory).reshape(self.height, self.width, 4)
            self.pixels.fill(0)
            self.previous_area = None
            self.previous_web = None
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        if self.capture is not None:
            self.capture.stop()
        if self.window:
            self.destroy(self.window)
        if self.previous_bitmap:
            self.select(self.dc, self.previous_bitmap)
        if self.bitmap:
            self.delete_object(self.bitmap)
        if self.dc:
            self.delete_dc(self.dc)
        if self.hotkey:
            self.unregister(None, EXIT_HOTKEY)
        if self.mutex:
            self.close_handle(self.mutex)

    def has_exit_message(self):
        while self.peek(ct.byref(self.message), None, 0, 0, 1):
            if self.message.message == WM_QUIT:
                return True
            if self.message.message == WM_HOTKEY and self.message.wParam == EXIT_HOTKEY:
                return True
            self.dispatch(ct.byref(self.message))
        return False

    def mouse(self):
        if self.cursor(ct.byref(self.point)):
            return self.point.x - self.origin.x, self.point.y - self.origin.y
        return None

    def desktop_changed(self):
        bounds = tuple(self.user.GetSystemMetrics(i) for i in range(76, 80))
        return bounds != (self.origin.x, self.origin.y, self.width, self.height)

    def primary_corner(self):
        bounds = w.RECT()
        work_area = bind(self.user, "SystemParametersInfoW", w.BOOL, w.UINT, w.UINT, ct.c_void_p, w.UINT)
        if work_area(48, 0, ct.byref(bounds), 0):
            return np.array([bounds.right - self.origin.x, bounds.top - self.origin.y])
        return np.array([self.user.GetSystemMetrics(0) - self.origin.x, -self.origin.y])

    def draw(self, surface, opacity, area, web=None, web_origin=None):
        x, y, width, height = area
        pixels = self.pixels[y:y + height, x:x + width]
        if self.previous_area is not None:
            self.previous_area.fill(0)
        if self.previous_web is not None:
            self.previous_web.fill(0)
        self.previous_area = pixels
        screen = pygame.surfarray.pixels3d(surface).transpose(1, 0, 2)
        pixels[:, :, :3] = screen[:, :, ::-1]
        # RGB is premultiplied against black. Build a dark silhouette so
        # the legs stay readable over white windows.
        alpha = pixels[:, :, 3]
        np.maximum(screen[:, :, 0], screen[:, :, 1], out=alpha)
        np.maximum(alpha, screen[:, :, 2], out=alpha)
        np.maximum(alpha, opacity, out=alpha)
        if web is not None:
            web_x, web_y = web_origin
            web_h, web_w = web.shape[:2]
            behind = self.pixels[web_y:web_y + web_h, web_x:web_x + web_w]
            web = web[:behind.shape[0], :behind.shape[1]]
            uncovered = 255 - behind[:, :, 3:4].astype(np.uint16)
            # Keep the web behind the legs when the spider reaches it.
            behind += ((web * uncovered + 127) // 255).astype(np.uint8)
            self.previous_web = behind
        if not self.present(self.window, None, ct.byref(self.origin), ct.byref(self.size),
                            self.dc, ct.byref(self.source), 0, ct.byref(self.blend), 2):
            raise ct.WinError(ct.get_last_error())


def run_overlay(scene_factory, capture_cursor=True):
    if sys.platform != "win32":
        raise OSError("The desktop overlay requires Windows. Use --window to open the scene.")

    pygame.init()
    try:
        with DesktopOverlay() as overlay:
            # Keep glyphs around their original size on 1080p and scale down
            # the number of grid cells on ultra-wide or high-DPI desktops.
            scale = max(1.0, overlay.height / 1000, overlay.width / 1850)
            scene = scene_factory(size=(overlay.width / scale, overlay.height / scale), overlay=True)
            renderer = GlyphRenderer(scene.render_cols, scene.render_rows, scene.CELL_W, scene.CELL_H, scene.RAMP)
            scene.setup(renderer)
            screen_size = (overlay.width, overlay.height)
            ratio = scene.size / screen_size
            scene.set_corner(overlay.primary_corner() * ratio)
            web_origin = np.rint(scene.web_origin / ratio).astype(int)
            web_frames = {}
            for bend, surface in scene.web_frames.items():
                web_size = np.rint(np.array(surface.get_size()) / ratio).astype(int)
                scaled = pygame.transform.smoothscale(surface, web_size)
                rgb = pygame.surfarray.array3d(scaled).transpose(1, 0, 2)
                opacity = np.minimum(rgb.max(axis=2).astype(np.uint16) * 2, 255)
                web_frames[bend] = np.dstack((rgb[:, :, ::-1], opacity.astype(np.uint8)))
            frame = pygame.Surface(renderer.size, depth=32)
            clock = pygame.time.Clock()
            print(f"Arachnid Overlay | {overlay.exit_keys} to close | Ctrl+C in this terminal", flush=True)
            capture = CursorCapture(overlay) if capture_cursor else None
            overlay.capture = capture
            release_point = None

            first = True
            while not overlay.has_exit_message():
                if overlay.desktop_changed():
                    break
                dt = min(clock.tick(45) / 1000, 0.08)
                location = overlay.mouse()
                if location is None:
                    if scene.system_cursor:
                        capture.stop()
                        scene.system_cursor = False
                        scene.set_phase("hunt")
                    continue
                cursor = np.asarray(location)
                if release_point is not None:
                    if np.linalg.norm(cursor - release_point) < 30:
                        scene.cooldown = max(scene.cooldown, dt + 0.1)
                    else:
                        release_point = None
                previous_phase = scene.phase
                scene.advance(dt, cursor * ratio)
                if capture is not None:
                    if scene.phase == "bite" and previous_phase != "bite":
                        scene.system_cursor = capture.start()
                    if scene.system_cursor and (scene.phase == "hunt" or not capture.move(scene.prey / ratio)):
                        capture.stop()
                        scene.system_cursor = False
                        release_point = cursor
                data = scene.render()
                renderer.compose(surface=frame, **data)

                # Only scale and copy the region around visible glyphs. The
                # DIB stays full-screen, with transparent pixels outside it.
                visible_y, visible_x = np.where(data["dens"] > 0.015)
                col = max(0, int(visible_x.min()) - 4)
                row = max(0, int(visible_y.min()) - 4)
                end_col = min(scene.render_cols, int(visible_x.max()) + 5)
                end_row = min(scene.render_rows, int(visible_y.max()) + 5)
                cell_x, cell_y = scene.CELL_W, scene.CELL_H
                x, y = col * cell_x, row * cell_y
                end_x, end_y = end_col * cell_x, end_row * cell_y
                offset = scene.render_origin * [cell_x, cell_y]
                left, top = np.rint((offset + [x, y]) / ratio).astype(int)
                right, bottom = np.rint((offset + [end_x, end_y]) / ratio).astype(int)
                cropped_size = (right - left, bottom - top)
                crop = frame.subsurface((x, y, end_x - x, end_y - y))
                screen = pygame.transform.smoothscale(crop, cropped_size)
                opacity = np.rint(scene.opacity[row:end_row, col:end_col] * 255).astype(np.uint32)
                mask_cells = pygame.Surface((end_col - col, end_row - row), depth=32)
                pygame.surfarray.blit_array(mask_cells, (opacity * 0x010101).T)
                mask = pygame.transform.smoothscale(mask_cells, cropped_size)
                mask_pixels = pygame.surfarray.pixels3d(mask)
                overlay.draw(screen, mask_pixels[:, :, 0].T, (left, top, *cropped_size),
                             web_frames[scene.web_bend()], web_origin)
                del mask_pixels
                if first:
                    overlay.show(overlay.window, 4)  # SW_SHOWNOACTIVATE
                    first = False
    finally:
        pygame.quit()

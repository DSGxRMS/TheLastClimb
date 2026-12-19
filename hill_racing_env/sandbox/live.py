"""A real-time driving window for keyboard and Python controller runs."""

import math

import pygame

from ..envs.hill_racing import FPS, car_sprite, head_sprite, torso_sprite, wheel_sprite
from .controls import brake, command, forward, reverse
from .environment import GROUND_Y_M, SPAWN_X_M
from .maps import SPACING_M
from .starter_controller import control as starter_control


MODE_KEYS = {pygame.K_1: "keyboard", pygame.K_KP1: "keyboard",
             pygame.K_2: "controller", pygame.K_KP2: "controller"}
MODE_SCANCODES = {pygame.KSCAN_1: "keyboard", pygame.KSCAN_KP1: "keyboard",
                  pygame.KSCAN_2: "controller", pygame.KSCAN_KP2: "controller"}


def keyboard_action(keys):
    if keys[pygame.K_SPACE]:
        return brake()
    forward_pressed = keys[pygame.K_RIGHT] or keys[pygame.K_d]
    reverse_pressed = keys[pygame.K_LEFT] or keys[pygame.K_a]
    boost = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
    if forward_pressed and not reverse_pressed:
        return forward(boost=boost)
    if reverse_pressed and not forward_pressed:
        return reverse()
    return command()


class LiveView:
    def __init__(self):
        self.screen = pygame.display.set_mode((1100, 620), pygame.RESIZABLE)
        pygame.display.set_caption("Hill Climb Lab")
        self.label = pygame.font.SysFont("sans", 17, bold=True)
        self.detail = pygame.font.SysFont("sans", 15)
        self.title = pygame.font.SysFont("sans", 32, bold=True)
        self.last_pickup_tick = -FPS
        self.show_sensor = False
        self.mode_buttons = {}

    def _text(self, text, position, font, color=(230, 241, 230)):
        self.screen.blit(font.render(text, True, color), position)

    def _icon(self, point):
        x, y = point
        pygame.draw.rect(self.screen, "#172b25", (x - 13, y - 14, 26, 26), border_radius=6)
        pygame.draw.rect(self.screen, "#f3a66f", (x - 10, y - 8, 20, 17), border_radius=3)
        pygame.draw.rect(self.screen, "#f3a66f", (x - 7, y - 12, 9, 7), 2, border_radius=2)
        pygame.draw.line(self.screen, "#8c472d", (x - 5, y - 4), (x + 5, y + 5), 2)
        pygame.draw.line(self.screen, "#8c472d", (x + 5, y - 4), (x - 5, y + 5), 2)

    def _vehicle(self, env, frame, project, scale):
        car = env.agent.car
        torso = car.person.torso.body
        torso_image = pygame.transform.smoothscale(torso_sprite, (round(0.72 * scale), round(1.45 * scale)))
        torso_image = pygame.transform.rotate(torso_image, -math.degrees(torso.angle))
        torso_center = project(torso.position.x - SPAWN_X_M, GROUND_Y_M - torso.position.y)
        self.screen.blit(torso_image, torso_image.get_rect(center=torso_center))
        for prefix, wheel in zip(("rear", "front"), car.wheels):
            tire = pygame.transform.rotozoom(
                wheel_sprite, -math.degrees(wheel.body.angle), 1.2 * scale / wheel_sprite.get_width()
            )
            center = project(frame[f"{prefix}_wheel_distance_m"], frame[f"{prefix}_wheel_elevation_m"])
            self.screen.blit(tire, tire.get_rect(center=center))
        chassis = pygame.transform.smoothscale(car_sprite, (round(4.55 * scale), round(2.15 * scale)))
        chassis = pygame.transform.rotate(chassis, frame["pitch_deg"])
        center = project(frame["distance_m"], frame["elevation_m"] + 0.30)
        self.screen.blit(chassis, chassis.get_rect(center=center))
        head = pygame.transform.rotozoom(
            head_sprite, -math.degrees(car.person.head.body.angle), 1.17 * scale / head_sprite.get_width()
        )
        head_center = project(frame["head_distance_m"], frame["head_elevation_m"])
        self.screen.blit(head, head.get_rect(center=head_center))

    def _hud(self, env, frame, mode, paused):
        width, height = self.screen.get_size()
        pygame.draw.rect(self.screen, "#172b25", (16, 16, 217, 91), border_radius=10)
        self._text(f"Fuel  {frame['fuel_remaining']:.1f} / {env.fuel_capacity:g}", (29, 26), self.label)
        bar = pygame.Rect(29, 54, 190, 14)
        pygame.draw.rect(self.screen, "#3b544a", bar, border_radius=5)
        filled = bar.copy()
        filled.width = round(bar.width * frame["fuel_fraction"])
        if filled.width:
            color = "#f3a66f" if frame["fuel_fraction"] < 0.25 else "#8cdaa6"
            pygame.draw.rect(self.screen, color, filled, border_radius=5)
        if frame["fuel_pickups_collected_x_m"]:
            self.last_pickup_tick = frame["tick"]
        note = "Fuel can ahead" if frame["fuel_pickup_visible"] else "Refill spawns at 30%"
        if frame["tick"] - self.last_pickup_tick < FPS:
            note = "Tank refilled"
        self._text(note, (29, 76), self.detail)

        labels = {"keyboard": "1  Keyboard", "controller": "2  Python controller"}
        self.mode_buttons = {}
        for index, (key, label) in enumerate(labels.items()):
            button = pygame.Rect(width - 320 + index * 151, 16, 144, 38)
            if key == "controller":
                button.width = 165
            active = mode == key
            pygame.draw.rect(self.screen, "#2f654e" if active else "#172b25", button, border_radius=7)
            self._text(label, (button.x + 11, button.y + 9), self.detail, "#e6f0e6")
            self.mode_buttons[key] = button

        pygame.draw.rect(self.screen, "#172b25", (0, height - 76, width, 76))
        self._text(
            f"{frame['distance_m']:.1f} / {frame['goal_m']:g} m    "
            f"{frame['speed_mps']:.1f} m/s    {frame['pitch_deg']:+.0f}°    {frame['time_s']:.2f} s",
            (19, height - 65), self.label,
        )
        self._text(
            "A/D or arrows  Drive    Space  Brake    Shift + forward  Boost    V  Sensors    P  Pause    Esc  Exit",
            (19, height - 36), self.detail,
        )
        if paused or frame["outcome"] != "running":
            status = "Paused" if paused else frame["outcome"].replace("_", " ").capitalize()
            title = self.title.render(status, True, "#eaf4ea")
            panel = title.get_rect(center=(width / 2, height / 3)).inflate(50, 36)
            pygame.draw.rect(self.screen, "#172b25", panel, border_radius=10)
            self.screen.blit(title, title.get_rect(center=panel.center))

    def draw(self, env, frame, mode, paused):
        width, height = self.screen.get_size()
        track = env.current_track
        scale = 32.0
        origin_x = frame["distance_m"] - width * 0.31 / scale
        origin_y = frame["ground_elevation_m"] + height * 0.65 / scale

        def project(x, y):
            return round((x - origin_x) * scale), round((origin_y - y) * scale)

        self.screen.fill("#c9ddd4")
        first = math.floor(origin_x / SPACING_M)
        last = math.ceil((origin_x + width / scale) / SPACING_M)
        ground = [project(i * SPACING_M, track.elevation(i * SPACING_M)) for i in range(first, last + 1)]
        pygame.draw.polygon(self.screen, "#34624d", [*ground, (ground[-1][0], height), (ground[0][0], height)])
        pygame.draw.lines(self.screen, "#5b9870", False, ground, 3)

        if self.show_sensor:
            for point, valid in zip(frame["track_ahead_xy_m"], frame["track_ahead_valid"]):
                if valid:
                    pygame.draw.circle(self.screen, "#f5dd8d", project(*point), 3)
        goal = frame["goal_m"]
        goal_x, goal_y = project(goal, track.elevation(goal))
        if 0 <= goal_x < width:
            pygame.draw.line(self.screen, "#172b25", (goal_x, goal_y), (goal_x, goal_y - 81), 3)
            for row in range(3):
                for col in range(4):
                    color = "#172b25" if (row + col) % 2 else "#f7e9c7"
                    pygame.draw.rect(self.screen, color, (goal_x + 2 + 8 * col, goal_y - 81 + 8 * row, 8, 8))
        for pickup in env.remaining_fuel_pickups:
            point = project(pickup.x_m, pickup.y_m)
            if -15 <= point[0] <= width + 15:
                self._icon(point)
        self._vehicle(env, frame, project, scale)
        self._hud(env, frame, mode, paused)
        pygame.display.flip()


def play_live(env, controller, *, mode, seed=None, on_frame=None):
    """Drive at display speed and return the last simulation frame."""
    if controller is None:
        controller = starter_control
    pygame.display.init()
    pygame.font.init()
    try:
        view = LiveView()
        clock = pygame.time.Clock()
        observation, frame = env.reset(seed=seed)
        if on_frame is not None:
            on_frame(frame, mode)
        paused = False
        view.draw(env, frame, mode, paused)
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return frame
                if event.type == pygame.KEYDOWN:
                    selected_mode = MODE_KEYS.get(event.key) or MODE_SCANCODES.get(getattr(event, "scancode", None))
                    if selected_mode:
                        mode = selected_mode
                    elif event.key == pygame.K_p and frame["outcome"] == "running":
                        paused = not paused
                    elif event.key == pygame.K_v:
                        view.show_sensor = not view.show_sensor
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if view.mode_buttons["keyboard"].collidepoint(event.pos):
                        mode = "keyboard"
                    elif view.mode_buttons["controller"].collidepoint(event.pos):
                        mode = "controller"
            if not paused and frame["outcome"] == "running":
                if mode == "controller":
                    action = controller(observation, frame)
                else:
                    action = keyboard_action(pygame.key.get_pressed())
                observation, _, _, _, frame = env.step(action)
                if on_frame is not None:
                    on_frame(frame, mode)
            view.draw(env, frame, mode, paused)
            clock.tick(FPS)
    finally:
        pygame.font.quit()
        pygame.display.quit()

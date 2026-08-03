#!/usr/bin/env python3
"""
Tiny Game Engine
================

A single-file, dependency-free 2.5D game engine for Python 3.9+.

It is deliberately a general engine, not a Doom/WAD reader:

  * World made from sectors and walls
  * First-person camera and perspective projection
  * Flat-colored floor and ceiling planes
  * Billboard sprites with depth testing
  * Player movement, sliding collision, and sprinting
  * Fixed timestep update loop
  * Optional Tk window for interactive play
  * PPM screenshot output when no GUI is available

Run it:

    python game_engine.py
    python game_engine.py --render demo.ppm

Controls in the window:
    W/S or Up/Down  move
    A/D             strafe
    Left/Right      turn
    Shift           sprint
    Esc             quit

The engine itself is the Engine, World, Camera, Wall, Sector, and Sprite
classes. Replace build_demo_world() with your own scene to use it as a base
for a small game.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


Color = Tuple[int, int, int]
BLACK: Color = (0, 0, 0)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def shade(color: Color, amount: float) -> Color:
    amount = clamp(amount, 0.0, 1.0)
    return tuple(int(channel * amount) for channel in color)  # type: ignore[return-value]


def mix(a: Color, b: Color, amount: float) -> Color:
    amount = clamp(amount, 0.0, 1.0)
    return tuple(int(x + (y - x) * amount) for x, y in zip(a, b))  # type: ignore[return-value]


@dataclass
class Vec2:
    x: float
    y: float

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vec2":
        return Vec2(self.x * scalar, self.y * scalar)

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        length = self.length()
        return self if length == 0 else self * (1.0 / length)


@dataclass
class Wall:
    a: Vec2
    b: Vec2
    color: Color = (90, 100, 125)
    height: float = 2.6
    solid: bool = True
    name: str = ""


@dataclass
class Sector:
    """A convex floor region used for plane coloring and collision context."""

    polygon: List[Vec2]
    floor: float = 0.0
    ceiling: float = 2.6
    floor_color: Color = (44, 49, 62)
    ceiling_color: Color = (21, 25, 37)
    fog_color: Color = (18, 21, 32)

    def contains(self, point: Vec2) -> bool:
        inside = False
        previous = self.polygon[-1]
        for current in self.polygon:
            if ((current.y > point.y) != (previous.y > point.y)) and (
                point.x < (previous.x - current.x) * (point.y - current.y)
                / max(1e-9, previous.y - current.y)
                + current.x
            ):
                inside = not inside
            previous = current
        return inside


@dataclass
class Sprite:
    position: Vec2
    color: Color = (220, 80, 80)
    width: float = 0.65
    height: float = 1.15
    name: str = "sprite"
    solid: bool = False
    bob: float = 0.0


@dataclass
class World:
    walls: List[Wall] = field(default_factory=list)
    sectors: List[Sector] = field(default_factory=list)
    sprites: List[Sprite] = field(default_factory=list)
    spawn: Vec2 = field(default_factory=lambda: Vec2(1.5, 1.5))
    spawn_angle: float = 0.0

    def sector_at(self, point: Vec2) -> Optional[Sector]:
        return next((sector for sector in self.sectors if sector.contains(point)), None)


@dataclass
class Camera:
    position: Vec2
    angle: float = 0.0
    height: float = 1.45
    fov: float = math.radians(78.0)
    pitch: float = 0.0


class Frame:
    """Small RGB framebuffer with a depth buffer."""

    def __init__(self, width: int, height: int, color: Color = BLACK):
        self.width = width
        self.height = height
        self.pixels: List[Color] = [color] * (width * height)
        self.depth: List[float] = [float("inf")] * (width * height)

    def clear(self, color: Color) -> None:
        self.pixels[:] = [color] * len(self.pixels)
        self.depth[:] = [float("inf")] * len(self.depth)

    def set(self, x: int, y: int, color: Color, depth: float = float("inf")) -> None:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return
        index = y * self.width + x
        if depth <= self.depth[index]:
            self.pixels[index] = color
            self.depth[index] = depth

    def pixel(self, x: int, y: int) -> Color:
        return self.pixels[y * self.width + x]


class Renderer:
    """Software column renderer. No external graphics package is required."""

    def __init__(self, width: int = 320, height: int = 200):
        self.width = width
        self.height = height
        self.focal = (width / 2.0) / math.tan(math.radians(78.0) / 2.0)

    def _camera_space(self, point: Vec2, camera: Camera) -> Tuple[float, float]:
        delta = point - camera.position
        cosine, sine = math.cos(camera.angle), math.sin(camera.angle)
        return delta.x * cosine + delta.y * sine, -delta.x * sine + delta.y * cosine

    def _project_y(self, world_z: float, distance: float, camera: Camera) -> float:
        horizon = self.height / 2.0 + camera.pitch
        return horizon - (world_z - camera.height) * self.focal / distance

    def _wall_intersection(
        self, start: Vec2, direction: Vec2, wall: Wall
    ) -> Optional[Tuple[float, float]]:
        edge = wall.b - wall.a
        denominator = direction.x * edge.y - direction.y * edge.x
        if abs(denominator) < 1e-8:
            return None
        relative = wall.a - start
        distance = (relative.x * edge.y - relative.y * edge.x) / denominator
        along = (relative.x * direction.y - relative.y * direction.x) / denominator
        if distance > 0.001 and 0.0 <= along <= 1.0:
            return distance, along
        return None

    def _draw_world_columns(self, frame: Frame, world: World, camera: Camera) -> None:
        """Cast one ray per screen column, then project the nearest wall."""
        cosine, sine = math.cos(camera.angle), math.sin(camera.angle)
        for x in range(self.width):
            camera_x = (x + 0.5 - self.width / 2.0) / self.focal
            direction = Vec2(
                cosine - sine * camera_x,
                sine + cosine * camera_x,
            ).normalized()
            nearest: Optional[Tuple[float, Wall, float]] = None
            for wall in world.walls:
                hit = self._wall_intersection(camera.position, direction, wall)
                if hit and (nearest is None or hit[0] < nearest[0]):
                    nearest = (hit[0], wall, hit[1])
            if nearest is None:
                continue
            distance, wall, along = nearest
            top = int(self._project_y(wall.height, distance, camera))
            bottom = int(self._project_y(0.0, distance, camera))
            if bottom < 0 or top >= self.height:
                continue
            # Distance fog keeps far surfaces readable without texture assets.
            lighting = 1.0 / (1.0 + distance * 0.055)
            wall_color = mix(wall.color, (22, 25, 38), 1.0 - lighting)
            for y in range(max(0, top), min(self.height, bottom + 1)):
                frame.set(x, y, wall_color, distance)

    def _draw_planes(self, frame: Frame, world: World, camera: Camera) -> None:
        """Draw flat floor/ceiling pixels where no wall has claimed depth."""
        cosine, sine = math.cos(camera.angle), math.sin(camera.angle)
        horizon = self.height / 2.0 + camera.pitch
        for y in range(self.height):
            vertical = y - horizon
            if abs(vertical) < 0.01:
                continue
            floor = vertical > 0
            for x in range(self.width):
                index = y * self.width + x
                if frame.depth[index] != float("inf"):
                    continue
                camera_x = (x + 0.5 - self.width / 2.0) / self.focal
                ray = Vec2(cosine - sine * camera_x, sine + cosine * camera_x).normalized()
                sector = world.sector_at(camera.position)
                if sector is None:
                    continue
                plane_z = sector.floor if floor else sector.ceiling
                distance = abs((plane_z - camera.height) * self.focal / vertical)
                if distance <= 0.01:
                    continue
                point = camera.position + ray * distance
                target = world.sector_at(point) or sector
                color = target.floor_color if floor else target.ceiling_color
                fog = 1.0 / (1.0 + distance * 0.035)
                # Subtle grid gives the demo world spatial readability while
                # keeping the renderer completely asset-free.
                grid = (int(math.floor(point.x)) + int(math.floor(point.y))) % 2
                if floor and grid:
                    color = mix(color, (70, 75, 92), 0.08)
                frame.set(x, y, mix(color, target.fog_color, 1.0 - fog), distance)

    def _draw_sprites(self, frame: Frame, world: World, camera: Camera) -> None:
        visible = []
        for sprite in world.sprites:
            forward, side = self._camera_space(sprite.position, camera)
            if forward > 0.1:
                visible.append((forward, side, sprite))
        for distance, side, sprite in sorted(visible, reverse=True, key=lambda item: item[0]):
            scale = self.focal / distance
            center = self.width / 2.0 + side * scale
            top = int(self._project_y(sprite.height + sprite.bob, distance, camera))
            bottom = int(self._project_y(sprite.bob, distance, camera))
            width = max(1, int(sprite.width * scale))
            left = int(center - width / 2)
            color = mix(sprite.color, (18, 20, 30), 1.0 - 1.0 / (1.0 + distance * 0.05))
            for x in range(left, left + width):
                if not 0 <= x < self.width:
                    continue
                # Billboard silhouette: rounded shoulders, narrower feet.
                normalized = abs((x - center) / max(1.0, width / 2.0))
                if normalized > 0.92:
                    continue
                for y in range(max(0, top), min(self.height, bottom + 1)):
                    frame.set(x, y, color, distance)

    def render(self, world: World, camera: Camera) -> Frame:
        frame = Frame(self.width, self.height)
        sector = world.sector_at(camera.position)
        frame.clear(sector.fog_color if sector else (18, 21, 32))
        self._draw_world_columns(frame, world, camera)
        self._draw_planes(frame, world, camera)
        self._draw_sprites(frame, world, camera)
        return frame


class Engine:
    """Game loop, input state, movement, and rendering orchestration."""

    def __init__(self, world: World, width: int = 320, height: int = 200):
        self.world = world
        self.camera = Camera(world.spawn, world.spawn_angle)
        self.renderer = Renderer(width, height)
        self.width, self.height = width, height
        self.keys: set[str] = set()
        self.running = True
        self.elapsed = 0.0
        self.frame: Optional[Frame] = None
        self.on_update: Optional[Callable[["Engine", float], None]] = None

    def press(self, key: str) -> None:
        self.keys.add(key.lower())

    def release(self, key: str) -> None:
        self.keys.discard(key.lower())

    def _blocked(self, position: Vec2, radius: float = 0.22) -> bool:
        for wall in self.world.walls:
            if not wall.solid:
                continue
            edge = wall.b - wall.a
            edge_length_sq = edge.dot(edge)
            if edge_length_sq == 0:
                continue
            t = clamp((position - wall.a).dot(edge) / edge_length_sq, 0.0, 1.0)
            closest = wall.a + edge * t
            if (position - closest).length() < radius:
                return True
        return False

    def update(self, delta: float) -> None:
        delta = min(delta, 0.05)
        self.elapsed += delta
        forward = (1 if "w" in self.keys or "up" in self.keys else 0) - (
            1 if "s" in self.keys or "down" in self.keys else 0
        )
        strafe = (1 if "d" in self.keys else 0) - (1 if "a" in self.keys else 0)
        turn = (1 if "right" in self.keys else 0) - (1 if "left" in self.keys else 0)
        self.camera.angle += turn * delta * 2.4
        speed = 3.4 if "shift" in self.keys else 2.1
        facing = Vec2(math.cos(self.camera.angle), math.sin(self.camera.angle))
        right = Vec2(-facing.y, facing.x)
        movement = (facing * forward + right * strafe)
        if movement.length():
            movement = movement.normalized() * (speed * delta)
            # Slide along walls by resolving each axis independently.
            candidate = Vec2(self.camera.position.x + movement.x, self.camera.position.y)
            if not self._blocked(candidate):
                self.camera.position = candidate
            candidate = Vec2(self.camera.position.x, self.camera.position.y + movement.y)
            if not self._blocked(candidate):
                self.camera.position = candidate
        for sprite in self.world.sprites:
            sprite.bob = math.sin(self.elapsed * 2.5 + sprite.position.x) * 0.04
        if self.on_update:
            self.on_update(self, delta)
        self.frame = self.renderer.render(self.world, self.camera)

    def run_headless(self, path: str) -> None:
        self.update(0.0)
        if self.frame:
            write_ppm(path, self.frame)


def add_box(world: World, x0: float, y0: float, x1: float, y1: float, color: Color, name: str = "") -> None:
    world.walls.extend(
        [
            Wall(Vec2(x0, y0), Vec2(x1, y0), color, name=name),
            Wall(Vec2(x1, y0), Vec2(x1, y1), color, name=name),
            Wall(Vec2(x1, y1), Vec2(x0, y1), color, name=name),
            Wall(Vec2(x0, y1), Vec2(x0, y0), color, name=name),
        ]
    )


def build_demo_world() -> World:
    """A small room/corridor scene demonstrating the engine primitives."""
    world = World()
    world.sectors.append(
        Sector(
            polygon=[Vec2(0, 0), Vec2(16, 0), Vec2(16, 12), Vec2(0, 12)],
            floor_color=(42, 49, 64),
            ceiling_color=(20, 24, 38),
            fog_color=(15, 19, 31),
        )
    )
    # Outer room, opening at the front so the player can see down the corridor.
    world.walls.extend(
        [
            Wall(Vec2(0, 0), Vec2(16, 0), (92, 108, 143), name="north"),
            Wall(Vec2(16, 0), Vec2(16, 12), (103, 88, 124), name="east"),
            Wall(Vec2(16, 12), Vec2(0, 12), (83, 113, 126), name="south"),
            Wall(Vec2(0, 12), Vec2(0, 0), (109, 100, 74), name="west"),
        ]
    )
    add_box(world, 5.2, 3.0, 7.4, 4.3, (138, 78, 83), "obstacle")
    add_box(world, 10.0, 7.2, 12.7, 9.1, (78, 129, 113), "crate")
    world.walls.append(Wall(Vec2(7.4, 5.8), Vec2(10.0, 5.8), (155, 116, 70), name="divider"))
    world.sprites.extend(
        [
            Sprite(Vec2(3.0, 3.0), (224, 177, 73), name="gold pickup"),
            Sprite(Vec2(11.5, 3.0), (87, 191, 220), name="blue beacon", width=0.8, height=1.5),
            Sprite(Vec2(13.0, 10.2), (218, 79, 101), name="red enemy", width=0.85, height=1.3),
        ]
    )
    world.spawn = Vec2(8.6, 10.4)
    world.spawn_angle = math.radians(-90)
    return world


def write_ppm(path: str, frame: Frame) -> None:
    with open(path, "wb") as handle:
        handle.write(f"P6\n{frame.width} {frame.height}\n255\n".encode("ascii"))
        handle.write(bytes(channel for color in frame.pixels for channel in color))


def run_tk(engine: Engine) -> None:
    try:
        import tkinter as tk
    except ImportError:
        print("Tk is not available; use --render output.ppm instead.", file=sys.stderr)
        engine.run_headless("game_engine.ppm")
        return

    root = tk.Tk()
    root.title("Tiny Game Engine")
    canvas = tk.Canvas(root, width=engine.width * 3, height=engine.height * 3, highlightthickness=0)
    canvas.pack()
    photo = tk.PhotoImage(width=engine.width, height=engine.height)
    canvas.create_image(0, 0, image=photo, anchor="nw")
    canvas.image = photo
    last = time.perf_counter()

    def key_down(event: object) -> None:
        key = getattr(event, "keysym", "")
        if key.lower() == "escape":
            engine.running = False
            root.destroy()
        else:
            engine.press(key)

    def key_up(event: object) -> None:
        engine.release(getattr(event, "keysym", ""))

    root.bind("<KeyPress>", key_down)
    root.bind("<KeyRelease>", key_up)
    root.focus_force()

    def tick() -> None:
        nonlocal last
        if not engine.running:
            return
        now = time.perf_counter()
        delta, last = now - last, now
        engine.update(delta)
        if engine.frame:
            rows = []
            for y in range(engine.height):
                rows.append("{" + " ".join("#%02x%02x%02x" % pixel for pixel in engine.frame.pixels[y * engine.width:(y + 1) * engine.width]) + "}")
            # Tk's native PhotoImage accepts a row-wise color list.
            photo.put(" ".join(rows))
        root.after(16, tick)

    tick()
    root.mainloop()


@dataclass
class Vec3:
    """Three-dimensional vector used by the Unity-like runtime."""

    x: float
    y: float
    z: float

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> "Vec3":
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "Vec3":
        return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vec3") -> "Vec3":
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def length(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> "Vec3":
        length = self.length()
        return self if length < 1e-9 else self / length


def rotate3(value: Vec3, rotation: Vec3) -> Vec3:
    """Euler rotation in degrees, applied pitch, yaw, then roll."""
    rx, ry, rz = (math.radians(angle) for angle in (rotation.x, rotation.y, rotation.z))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    # X rotation (pitch)
    x1, y1, z1 = value.x, value.y * cx - value.z * sx, value.y * sx + value.z * cx
    # Y rotation (yaw)
    x2, y2, z2 = x1 * cy + z1 * sy, y1, -x1 * sy + z1 * cy
    # Z rotation (roll)
    return Vec3(x2 * cz - y2 * sz, x2 * sz + y2 * cz, z2)


@dataclass
class Transform3D:
    position: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    rotation: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    scale: Vec3 = field(default_factory=lambda: Vec3(1.0, 1.0, 1.0))
    parent: Optional["Transform3D"] = None

    def world_position(self) -> Vec3:
        if not self.parent:
            return self.position
        parent_scale = self.parent.world_scale()
        local = Vec3(
            self.position.x * parent_scale.x,
            self.position.y * parent_scale.y,
            self.position.z * parent_scale.z,
        )
        return self.parent.world_position() + rotate3(local, self.parent.world_rotation())

    def world_rotation(self) -> Vec3:
        if not self.parent:
            return self.rotation
        parent = self.parent.world_rotation()
        return Vec3(parent.x + self.rotation.x, parent.y + self.rotation.y, parent.z + self.rotation.z)

    def world_scale(self) -> Vec3:
        if not self.parent:
            return self.scale
        parent = self.parent.world_scale()
        return Vec3(parent.x * self.scale.x, parent.y * self.scale.y, parent.z * self.scale.z)

    def transform_point(self, point: Vec3) -> Vec3:
        scaled = Vec3(point.x * self.scale.x, point.y * self.scale.y, point.z * self.scale.z)
        rotated = rotate3(scaled, self.rotation)
        if self.parent:
            return self.parent.transform_point(self.position + rotated)
        return self.position + rotated


@dataclass
class Mesh:
    vertices: List[Vec3]
    triangles: List[Tuple[int, int, int]]
    name: str = "mesh"
    # Optional per-vertex UV coordinates.  If omitted, the material falls
    # back to its solid color, which keeps old meshes source-compatible.
    uvs: Optional[List[Tuple[float, float]]] = None

    @staticmethod
    def cube(size: Vec3 = Vec3(1.0, 1.0, 1.0), name: str = "cube") -> "Mesh":
        x, y, z = size.x / 2, size.y / 2, size.z / 2
        vertices = [
            Vec3(-x, -y, -z), Vec3(x, -y, -z), Vec3(x, y, -z), Vec3(-x, y, -z),
            Vec3(-x, -y, z), Vec3(x, -y, z), Vec3(x, y, z), Vec3(-x, y, z),
        ]
        triangles = [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
            (1, 2, 6), (1, 6, 5), (0, 4, 7), (0, 7, 3),
        ]
        uvs = [(vertex.x / max(size.x, 1e-6) + 0.5, vertex.z / max(size.z, 1e-6) + 0.5) for vertex in vertices]
        return Mesh(vertices, triangles, name, uvs)

    @staticmethod
    def plane(width: float = 10.0, depth: float = 10.0, name: str = "plane") -> "Mesh":
        x, z = width / 2, depth / 2
        return Mesh(
            [Vec3(-x, 0, -z), Vec3(x, 0, -z), Vec3(x, 0, z), Vec3(-x, 0, z)],
            [(0, 2, 1), (0, 3, 2)],
            name,
            [(0, 0), (1, 0), (1, 1), (0, 1)],
        )

    @staticmethod
    def from_obj(path: str) -> "Mesh":
        """Load the geometry subset of a Wavefront OBJ file."""
        vertices: List[Vec3] = []
        texcoords: List[Tuple[float, float]] = []
        vertex_uvs: Dict[int, Tuple[float, float]] = {}
        triangles: List[Tuple[int, int, int]] = []
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == "v" and len(parts) >= 4:
                    vertices.append(Vec3(float(parts[1]), float(parts[2]), float(parts[3])))
                elif parts[0] == "vt" and len(parts) >= 3:
                    texcoords.append((float(parts[1]), float(parts[2])))
                elif parts[0] == "f" and len(parts) >= 4:
                    indexes = []
                    for part in parts[1:]:
                        values = part.split("/")
                        vertex_index = int(values[0])
                        vertex_index = len(vertices) + vertex_index if vertex_index < 0 else vertex_index - 1
                        indexes.append(vertex_index)
                        if len(values) > 1 and values[1]:
                            uv_index = int(values[1])
                            uv_index = len(texcoords) + uv_index if uv_index < 0 else uv_index - 1
                            if 0 <= uv_index < len(texcoords):
                                vertex_uvs.setdefault(vertex_index, texcoords[uv_index])
                    for index in range(1, len(indexes) - 1):
                        triangles.append((indexes[0], indexes[index], indexes[index + 1]))
        if not vertices or not triangles:
            raise ValueError(f"OBJ file has no renderable geometry: {path}")
        uvs = [vertex_uvs.get(index, (0.5, 0.5)) for index in range(len(vertices))] if vertex_uvs else None
        return Mesh(vertices, triangles, path, uvs)


class Texture2D:
    """Small RGB texture asset with procedural and PPM loading helpers."""

    def __init__(self, width: int, height: int, pixels: Sequence[Color]):
        if width <= 0 or height <= 0 or len(pixels) != width * height:
            raise ValueError("Texture2D dimensions and pixel count do not match")
        self.width, self.height = width, height
        self.pixels = list(pixels)

    def sample(self, u: float, v: float) -> Color:
        # Repeat addressing matches the common Unity material default.
        x = int(math.floor((u % 1.0) * self.width)) % self.width
        y = int(math.floor((1.0 - (v % 1.0)) * self.height)) % self.height
        return self.pixels[y * self.width + x]

    @staticmethod
    def checker(size: int = 8, first: Color = (220, 220, 220), second: Color = (45, 55, 75)) -> "Texture2D":
        pixels = []
        for y in range(size):
            for x in range(size):
                pixels.append(first if (x + y) % 2 == 0 else second)
        return Texture2D(size, size, pixels)

    @staticmethod
    def stripes(size: int = 16, first: Color = (50, 170, 210), second: Color = (16, 45, 80)) -> "Texture2D":
        pixels = []
        for y in range(size):
            for x in range(size):
                pixels.append(first if ((x // 2) + (y // 4)) % 2 == 0 else second)
        return Texture2D(size, size, pixels)

    @staticmethod
    def from_ppm(path: str) -> "Texture2D":
        """Load binary P6 or plain P3 PPM files without Pillow."""
        data = open(path, "rb").read()
        tokens: List[bytes] = []
        index = 0
        while len(tokens) < 4 and index < len(data):
            while index < len(data) and data[index] in b" \t\r\n":
                index += 1
            if index < len(data) and data[index] == ord("#"):
                index = data.find(b"\n", index)
                continue
            end = index
            while end < len(data) and data[end] not in b" \t\r\n":
                end += 1
            tokens.append(data[index:end])
            index = end
        if len(tokens) < 4 or tokens[0] not in (b"P3", b"P6"):
            raise ValueError("only P3 and P6 PPM textures are supported")
        width, height, maximum = (int(token) for token in tokens[1:4])
        if maximum != 255:
            raise ValueError("PPM texture must use max value 255")
        if tokens[0] == b"P6":
            while index < len(data) and data[index] in b" \t\r\n":
                index += 1
            raw = data[index:index + width * height * 3]
        else:
            values = []
            for token in data[index:].split():
                if token.startswith(b"#"):
                    continue
                values.append(int(token))
            raw = bytes(values)
        return Texture2D(width, height, [tuple(raw[i:i + 3]) for i in range(0, len(raw), 3)])  # type: ignore[arg-type]

    @staticmethod
    def from_png(path: str) -> "Texture2D":
        """Load non-interlaced RGB/RGBA PNGs with the Python standard library."""
        data = pathlib.Path(path).read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("not a PNG file")
        position = 8
        width = height = bit_depth = color_type = None
        compressed = bytearray()
        while position + 8 <= len(data):
            length = int.from_bytes(data[position:position + 4], "big")
            kind = data[position + 4:position + 8]
            payload = data[position + 8:position + 8 + length]
            position += 12 + length
            if kind == b"IHDR":
                width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
                if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
                    raise ValueError("PNG must be 8-bit non-interlaced RGB or RGBA")
            elif kind == b"IDAT":
                compressed.extend(payload)
            elif kind == b"IEND":
                break
        if width is None or height is None:
            raise ValueError("PNG has no IHDR")
        raw = zlib.decompress(bytes(compressed))
        channels = 4 if color_type == 6 else 3
        stride = width * channels
        rows: List[bytes] = []
        cursor = 0
        previous = bytearray(stride)
        for _ in range(height):
            filter_type = raw[cursor]
            cursor += 1
            row = bytearray(raw[cursor:cursor + stride])
            cursor += stride
            for index in range(stride):
                left = row[index - channels] if index >= channels else 0
                above = previous[index]
                upper_left = previous[index - channels] if index >= channels else 0
                if filter_type == 1:
                    row[index] = (row[index] + left) & 255
                elif filter_type == 2:
                    row[index] = (row[index] + above) & 255
                elif filter_type == 3:
                    row[index] = (row[index] + ((left + above) // 2)) & 255
                elif filter_type == 4:
                    estimate = left + above - upper_left
                    distances = (abs(estimate - left), abs(estimate - above), abs(estimate - upper_left))
                    row[index] = (row[index] + (left if distances[0] <= distances[1] and distances[0] <= distances[2] else above if distances[1] <= distances[2] else upper_left)) & 255
                elif filter_type != 0:
                    raise ValueError(f"unsupported PNG filter {filter_type}")
            rows.append(bytes(row))
            previous = row
        pixels = [
            tuple(rows[y][x * channels:x * channels + 3])
            for y in range(height) for x in range(width)
        ]
        return Texture2D(width, height, pixels)  # type: ignore[arg-type]

    @staticmethod
    def from_file(path: str) -> "Texture2D":
        suffix = pathlib.Path(path).suffix.lower()
        if suffix == ".png":
            return Texture2D.from_png(path)
        if suffix == ".ppm":
            return Texture2D.from_ppm(path)
        raise ValueError("supported texture formats are PNG and PPM")


@dataclass
class Material3D:
    color: Color = (190, 200, 220)
    emission: Color = (0, 0, 0)
    metallic: float = 0.0
    roughness: float = 0.75
    double_sided: bool = False
    wireframe: bool = False
    texture: Optional[Texture2D] = None

    def sample(self, u: float, v: float) -> Color:
        return self.texture.sample(u, v) if self.texture else self.color


class Component3D:
    """Base class for attachable Unity-like behaviours."""

    def __init__(self) -> None:
        self.game_object: Optional["GameObject3D"] = None
        self.enabled = True

    @property
    def transform(self) -> Transform3D:
        if not self.game_object:
            raise RuntimeError("component is not attached to a GameObject")
        return self.game_object.transform

    def start(self, scene: "Scene3D") -> None:
        pass

    def update(self, scene: "Scene3D", delta: float) -> None:
        pass


class GameObject3D:
    def __init__(self, name: str = "GameObject", position: Optional[Vec3] = None):
        self.name = name
        self.transform = Transform3D(position=position or Vec3(0, 0, 0))
        self.components: List[Component3D] = []
        self.children: List["GameObject3D"] = []
        self.active = True

    def add(self, component: Component3D) -> Component3D:
        component.game_object = self
        self.components.append(component)
        return component

    def get(self, component_type: type) -> Optional[Component3D]:
        return next((component for component in self.components if isinstance(component, component_type)), None)

    def add_child(self, child: "GameObject3D") -> "GameObject3D":
        child.transform.parent = self.transform
        self.children.append(child)
        return child


class MeshRenderer3D(Component3D):
    def __init__(self, mesh: Mesh, material: Optional[Material3D] = None):
        super().__init__()
        self.mesh = mesh
        self.material = material or Material3D()


class Camera3D(Component3D):
    def __init__(self, fov: float = 75.0, near: float = 0.05, far: float = 200.0):
        super().__init__()
        self.fov, self.near, self.far = fov, near, far
        self.clear_color: Color = (20, 25, 40)
        self.active = True


class Light3D(Component3D):
    def __init__(
        self,
        kind: str = "directional",
        color: Color = (255, 255, 255),
        intensity: float = 1.0,
        range: float = 10.0,
    ):
        super().__init__()
        self.kind, self.color, self.intensity, self.range = kind, color, intensity, range


class Collider3D(Component3D):
    def __init__(self, size: Optional[Vec3] = None, radius: float = 0.5):
        super().__init__()
        self.size, self.radius = size or Vec3(1, 1, 1), radius
        self.is_trigger = False


class Rigidbody3D(Component3D):
    def __init__(self, mass: float = 1.0, use_gravity: bool = True):
        super().__init__()
        self.mass, self.use_gravity = mass, use_gravity
        self.velocity = Vec3(0, 0, 0)
        self.drag = 0.05
        self.grounded = False

    def update(self, scene: "Scene3D", delta: float) -> None:
        if self.use_gravity:
            self.velocity.y -= 9.81 * delta
        self.velocity = self.velocity * max(0.0, 1.0 - self.drag * delta)
        self.transform.position = self.transform.position + self.velocity * delta
        if self.transform.position.y < 0:
            self.transform.position.y = 0
            self.velocity.y = 0
            self.grounded = True


class Scene3D:
    def __init__(self):
        self.objects: List[GameObject3D] = []
        self.time = 0.0
        self.started = False

    def add(self, game_object: GameObject3D) -> GameObject3D:
        self.objects.append(game_object)
        return game_object

    def find(self, name: str) -> Optional[GameObject3D]:
        return next((obj for obj in self.all_objects() if obj.name == name), None)

    def all_objects(self) -> Iterable[GameObject3D]:
        def walk(game_object: GameObject3D) -> Iterable[GameObject3D]:
            yield game_object
            for child in game_object.children:
                yield from walk(child)
        for game_object in self.objects:
            yield from walk(game_object)

    def components(self, component_type: type) -> Iterable[Component3D]:
        for game_object in self.all_objects():
            if game_object.active:
                for component in game_object.components:
                    if component.enabled and isinstance(component, component_type):
                        yield component

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        for component in self.components(Component3D):
            component.start(self)

    def update(self, delta: float) -> None:
        self.start()
        self.time += delta
        for component in list(self.components(Component3D)):
            component.update(self, delta)


class Renderer3D:
    """CPU triangle rasterizer with perspective projection and depth testing."""

    def __init__(self, width: int = 640, height: int = 360):
        self.width, self.height = width, height

    @staticmethod
    def _camera_point(point: Vec3, camera: Transform3D) -> Vec3:
        relative = point - camera.world_position()
        rotation = camera.world_rotation()
        return rotate3(relative, Vec3(-rotation.x, -rotation.y, -rotation.z))

    def _project(self, point: Vec3, camera: Camera3D) -> Optional[Tuple[float, float, float]]:
        camera_point = self._camera_point(point, camera.transform)
        if camera_point.z < camera.near or camera_point.z > camera.far:
            return None
        f = (self.width / 2.0) / math.tan(math.radians(camera.fov) / 2.0)
        return (
            self.width / 2.0 + camera_point.x * f / camera_point.z,
            self.height / 2.0 - camera_point.y * f / camera_point.z,
            camera_point.z,
        )

    @staticmethod
    def _lit_color(material: Material3D, normal: Vec3, center: Vec3, lights: Sequence[Light3D]) -> Color:
        result = [float(channel) for channel in material.emission]
        ambient = 0.18
        for channel in range(3):
            result[channel] += material.color[channel] * ambient
        for light in lights:
            light_position = light.transform.world_position()
            if light.kind == "directional":
                direction = rotate3(Vec3(0, 0, 1), light.transform.world_rotation()).normalized() * -1
                amount = max(0.0, normal.dot(direction)) * light.intensity
            else:
                delta = light_position - center
                distance = delta.length()
                if distance > light.range:
                    continue
                amount = max(0.0, normal.dot(delta.normalized())) * light.intensity * (1.0 - distance / light.range)
            for channel in range(3):
                result[channel] += material.color[channel] * amount * (light.color[channel] / 255.0)
        return tuple(int(clamp(value, 0, 255)) for value in result)  # type: ignore[return-value]

    def render(self, scene: Scene3D, camera: Camera3D) -> Frame:
        frame = Frame(self.width, self.height, camera.clear_color)
        lights = list(scene.components(Light3D))
        for renderer in scene.components(MeshRenderer3D):
            mesh = renderer.mesh
            material = renderer.material
            world_vertices = [renderer.transform.transform_point(vertex) for vertex in mesh.vertices]
            for i0, i1, i2 in mesh.triangles:
                if max(i0, i1, i2) >= len(world_vertices):
                    continue
                a, b, c = world_vertices[i0], world_vertices[i1], world_vertices[i2]
                normal = (b - a).cross(c - a).normalized()
                view = (camera.transform.world_position() - a).normalized()
                if not material.double_sided and normal.dot(view) <= 0:
                    continue
                pa, pb, pc = (self._project(point, camera) for point in (a, b, c))
                if pa is None or pb is None or pc is None:
                    continue
                min_x = max(0, int(math.floor(min(pa[0], pb[0], pc[0]))))
                max_x = min(self.width - 1, int(math.ceil(max(pa[0], pb[0], pc[0]))))
                min_y = max(0, int(math.floor(min(pa[1], pb[1], pc[1]))))
                max_y = min(self.height - 1, int(math.ceil(max(pa[1], pb[1], pc[1]))))
                area = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
                if abs(area) < 1e-9:
                    continue
                base_color = material.sample(0.5, 0.5)
                color = self._lit_color(Material3D(base_color, material.emission, material.metallic, material.roughness, material.double_sided, material.wireframe), normal, (a + b + c) / 3.0, lights)
                uv_a = mesh.uvs[i0] if mesh.uvs and i0 < len(mesh.uvs) else (0.5, 0.5)
                uv_b = mesh.uvs[i1] if mesh.uvs and i1 < len(mesh.uvs) else (0.5, 0.5)
                uv_c = mesh.uvs[i2] if mesh.uvs and i2 < len(mesh.uvs) else (0.5, 0.5)
                for y in range(min_y, max_y + 1):
                    for x in range(min_x, max_x + 1):
                        w0 = ((pb[1] - pc[1]) * (x - pc[0]) + (pc[0] - pb[0]) * (y - pc[1])) / area
                        w1 = ((pc[1] - pa[1]) * (x - pc[0]) + (pa[0] - pc[0]) * (y - pc[1])) / area
                        w2 = 1.0 - w0 - w1
                        if w0 < 0 or w1 < 0 or w2 < 0:
                            continue
                        depth = pa[2] * w0 + pb[2] * w1 + pc[2] * w2
                        if material.texture:
                            u = uv_a[0] * w0 + uv_b[0] * w1 + uv_c[0] * w2
                            v = uv_a[1] * w0 + uv_b[1] * w1 + uv_c[1] * w2
                            tex_color = material.sample(u, v)
                            color = self._lit_color(Material3D(tex_color, material.emission, material.metallic, material.roughness, material.double_sided, material.wireframe), normal, (a + b + c) / 3.0, lights)
                        frame.set(x, y, color, depth)
        return frame


class FirstPersonController3D(Component3D):
    """Built-in keyboard controller for a camera GameObject."""

    def __init__(self, speed: float = 4.0, turn_speed: float = 90.0):
        super().__init__()
        self.speed, self.turn_speed = speed, turn_speed
        self.keys: set[str] = set()

    def press(self, key: str) -> None:
        self.keys.add(key.lower())

    def release(self, key: str) -> None:
        self.keys.discard(key.lower())

    def update(self, scene: Scene3D, delta: float) -> None:
        turn = (1 if "right" in self.keys else 0) - (1 if "left" in self.keys else 0)
        self.transform.rotation.y += turn * self.turn_speed * delta
        forward = (1 if "w" in self.keys or "up" in self.keys else 0) - (1 if "s" in self.keys or "down" in self.keys else 0)
        strafe = (1 if "d" in self.keys else 0) - (1 if "a" in self.keys else 0)
        yaw = math.radians(self.transform.rotation.y)
        movement = Vec3(math.sin(yaw) * forward + math.cos(yaw) * strafe, 0, math.cos(yaw) * forward - math.sin(yaw) * strafe)
        if movement.length():
            movement = movement.normalized() * self.speed * delta
            candidate = self.transform.position + Vec3(movement.x, 0, 0)
            if not self._blocked(scene, candidate):
                self.transform.position = candidate
            candidate = self.transform.position + Vec3(0, 0, movement.z)
            if not self._blocked(scene, candidate):
                self.transform.position = candidate
        self.transform.position.y = max(0.2, self.transform.position.y)

    def _blocked(self, scene: Scene3D, position: Vec3) -> bool:
        """Simple character-vs-AABB collision used by terminal play mode."""
        for collider in scene.components(Collider3D):
            if collider.game_object is self.game_object or collider.is_trigger:
                continue
            center = collider.transform.world_position()
            scale = collider.transform.world_scale()
            half = Vec3(
                abs(collider.size.x * scale.x) / 2 + 0.28,
                abs(collider.size.y * scale.y) / 2,
                abs(collider.size.z * scale.z) / 2 + 0.28,
            )
            if (
                center.x - half.x <= position.x <= center.x + half.x
                and center.z - half.z <= position.z <= center.z + half.z
                and position.y <= center.y + half.y
                and position.y + 1.6 >= center.y - half.y
            ):
                return True
        return False


def create_room_3d(
    scene: Scene3D,
    name: str,
    origin: Vec3,
    size: Vec3,
    wall_material: Optional[Material3D] = None,
    floor_material: Optional[Material3D] = None,
) -> GameObject3D:
    """Create a closed 2.5D-style room from regular 3D mesh objects."""
    wall_material = wall_material or Material3D((105, 120, 150))
    floor_material = floor_material or Material3D((48, 55, 70))
    root = scene.add(GameObject3D(name, origin))
    root.editor_spec = {
        "name": name,
        "type": "room",
        "position": [origin.x, origin.y, origin.z],
        "size": [size.x, size.y, size.z],
    }
    floor = root.add_child(GameObject3D(name + "_floor"))
    floor.add(MeshRenderer3D(Mesh.plane(size.x, size.z), floor_material))
    wall_mesh = Mesh.cube(Vec3(size.x, size.y, 0.15), name + "_walls")
    walls = root.add_child(GameObject3D(name + "_walls", Vec3(0, size.y / 2, -size.z / 2)))
    walls.add(MeshRenderer3D(wall_mesh, wall_material))
    walls.add(Collider3D(Vec3(size.x, size.y, 0.15)))
    side = root.add_child(GameObject3D(name + "_side", Vec3(-size.x / 2, size.y / 2, 0)))
    side.add(MeshRenderer3D(Mesh.cube(Vec3(0.15, size.y, size.z)), wall_material))
    side.add(Collider3D(Vec3(0.15, size.y, size.z)))
    side2 = root.add_child(GameObject3D(name + "_side2", Vec3(size.x / 2, size.y / 2, 0)))
    side2.add(MeshRenderer3D(Mesh.cube(Vec3(0.15, size.y, size.z)), wall_material))
    side2.add(Collider3D(Vec3(0.15, size.y, size.z)))
    back = root.add_child(GameObject3D(name + "_back", Vec3(0, size.y / 2, size.z / 2)))
    back.add(MeshRenderer3D(Mesh.cube(Vec3(size.x, size.y, 0.15)), wall_material))
    back.add(Collider3D(Vec3(size.x, size.y, 0.15)))
    return root


def build_unity_demo_scene() -> Tuple[Scene3D, Camera3D, FirstPersonController3D]:
    scene = Scene3D()
    create_room_3d(scene, "MainRoom", Vec3(0, 0, 6), Vec3(14, 3.5, 18))
    floor = scene.add(GameObject3D("Floor", Vec3(0, -0.08, 6)))
    floor.add(MeshRenderer3D(Mesh.plane(14, 18), Material3D((48, 58, 74))))
    for position, color, size, texture in [
        (Vec3(-3, 0.9, 5), (195, 74, 85), Vec3(1.8, 1.8, 1.8), Texture2D.checker(16, (220, 80, 84), (75, 24, 38))),
        (Vec3(1, 1.2, 8), (61, 155, 202), Vec3(2.4, 2.4, 2.4), Texture2D.stripes(16)),
        (Vec3(3.7, 0.65, 3), (218, 172, 67), Vec3(1.3, 1.3, 1.3), Texture2D.checker(8, (238, 183, 68), (82, 51, 20))),
    ]:
        obj = scene.add(GameObject3D("Cube", position))
        obj.transform.rotation = Vec3(0, 35, 0)
        obj.add(MeshRenderer3D(Mesh.cube(size), Material3D(color, roughness=0.45, texture=texture)))
        obj.add(Collider3D(size))
    light = scene.add(GameObject3D("Sun", Vec3(0, 6, 2)))
    light.transform.rotation = Vec3(-45, -25, 0)
    light.add(Light3D("directional", (255, 244, 218), 1.15))
    lamp = scene.add(GameObject3D("Lamp", Vec3(-2, 2.3, 4)))
    lamp.add(Light3D("point", (120, 180, 255), 3.0, 7.0))
    camera_object = scene.add(GameObject3D("Player", Vec3(0, 1.55, -1)))
    camera = camera_object.add(Camera3D(75, 0.05, 150))
    controller = camera_object.add(FirstPersonController3D())
    return scene, camera, controller


def _vec3(value: object, default: Vec3 = Vec3(0, 0, 0)) -> Vec3:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return Vec3(float(value[0]), float(value[1]), float(value[2]))
    return Vec3(default.x, default.y, default.z)


def _color(value: object, default: Color = (190, 200, 220)) -> Color:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return tuple(int(clamp(float(channel), 0, 255)) for channel in value[:3])  # type: ignore[return-value]
    return default


def _bool_or_dict(value: object) -> Tuple[bool, Dict[str, object]]:
    if isinstance(value, dict):
        return True, value
    return bool(value), {}


def _material_from_spec(spec: Dict[str, object], base_dir: pathlib.Path) -> Material3D:
    material_data = spec.get("material", {})
    material_data = material_data if isinstance(material_data, dict) else {}
    color = _color(material_data.get("color", spec.get("color", [190, 200, 220])))
    texture_value = material_data.get("texture", spec.get("texture"))
    texture = None
    if isinstance(texture_value, str) and texture_value:
        texture_path = pathlib.Path(texture_value)
        texture_path = texture_path if texture_path.is_absolute() else base_dir / texture_path
        texture = Texture2D.from_file(str(texture_path))
    return Material3D(
        color=color,
        emission=_color(material_data.get("emission", [0, 0, 0])),
        metallic=float(material_data.get("metallic", 0.0)),
        roughness=float(material_data.get("roughness", 0.75)),
        double_sided=bool(material_data.get("double_sided", False)),
        wireframe=bool(material_data.get("wireframe", False)),
        texture=texture,
    )


def _attach_components(obj: GameObject3D, spec: Dict[str, object], size: Vec3) -> None:
    collider_value, collider_data = _bool_or_dict(spec.get("collider", False))
    if collider_value:
        collider_size = _vec3(collider_data.get("size"), size)
        collider = obj.add(Collider3D(collider_size, float(collider_data.get("radius", 0.5))))
        collider.is_trigger = bool(collider_data.get("trigger", False))
    rigidbody_value, rigidbody_data = _bool_or_dict(spec.get("rigidbody", False))
    if rigidbody_value:
        obj.add(Rigidbody3D(float(rigidbody_data.get("mass", 1.0)), bool(rigidbody_data.get("gravity", True))))


def _object_from_spec(scene: Scene3D, spec: Dict[str, object], base_dir: pathlib.Path) -> GameObject3D:
    name = str(spec.get("name", "GameObject"))
    kind = str(spec.get("type", spec.get("mesh", "box"))).lower()
    position = _vec3(spec.get("position"))
    obj = GameObject3D(name, position)
    obj.transform.rotation = _vec3(spec.get("rotation"))
    obj.transform.scale = _vec3(spec.get("scale"), Vec3(1, 1, 1))
    obj.tags = list(spec.get("tags", [])) if isinstance(spec.get("tags", []), list) else []
    obj.layer = int(spec.get("layer", 0))
    obj.editor_spec = dict(spec)
    if kind in ("box", "cube"):
        size = _vec3(spec.get("size"), Vec3(1, 1, 1))
        obj.add(MeshRenderer3D(Mesh.cube(size), _material_from_spec(spec, base_dir)))
        _attach_components(obj, spec, size)
    elif kind in ("plane", "floor"):
        size = _vec3(spec.get("size"), Vec3(10, 1, 10))
        obj.add(MeshRenderer3D(Mesh.plane(size.x, size.z), _material_from_spec(spec, base_dir)))
        _attach_components(obj, spec, Vec3(size.x, 0.1, size.z))
    elif kind in ("model", "obj"):
        model_path_value = spec.get("path", spec.get("model"))
        if not isinstance(model_path_value, str):
            raise ValueError(f"{name}: model objects need a path")
        model_path = pathlib.Path(model_path_value)
        model_path = model_path if model_path.is_absolute() else base_dir / model_path
        mesh = Mesh.from_obj(str(model_path))
        obj.add(MeshRenderer3D(mesh, _material_from_spec(spec, base_dir)))
        _attach_components(obj, spec, _vec3(spec.get("collider_size"), Vec3(1, 1, 1)))
    elif kind == "light":
        obj.add(Light3D(
            str(spec.get("light_type", "point")),
            _color(spec.get("color"), (255, 255, 255)),
            float(spec.get("intensity", 1.0)),
            float(spec.get("range", 10.0)),
        ))
    elif kind == "room":
        return create_room_3d(
            scene,
            name,
            position,
            _vec3(spec.get("size"), Vec3(12, 3, 12)),
            _material_from_spec(spec, base_dir),
            Material3D(_color(spec.get("floor_color"), (48, 55, 70))),
        )
    else:
        raise ValueError(f"{name}: unknown object type {kind}")
    return scene.add(obj)


def load_scene_file(path: str, width: int = 320, height: int = 200) -> Tuple[Scene3D, Camera3D, FirstPersonController3D]:
    """Load an editable JSON scene and return a playable terminal runtime."""
    scene_path = pathlib.Path(path)
    raw = json.loads(scene_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("scene root must be a JSON object")
    scene = Scene3D()
    for spec in raw.get("objects", []):
        if isinstance(spec, dict):
            _object_from_spec(scene, spec, scene_path.parent)
    camera_spec = raw.get("camera", {})
    camera_spec = camera_spec if isinstance(camera_spec, dict) else {}
    player = scene.add(GameObject3D(
        str(camera_spec.get("name", "Player")),
        _vec3(camera_spec.get("position"), Vec3(0, 1.55, -4)),
    ))
    player.transform.rotation = _vec3(camera_spec.get("rotation"))
    camera = player.add(Camera3D(
        float(camera_spec.get("fov", 75)),
        float(camera_spec.get("near", 0.05)),
        float(camera_spec.get("far", 200)),
    ))
    camera.clear_color = _color(camera_spec.get("clear_color"), (20, 25, 40))
    controller = player.add(FirstPersonController3D(
        float(camera_spec.get("speed", 4.0)),
        float(camera_spec.get("turn_speed", 90.0)),
    ))
    return scene, camera, controller


def _spec_from_object(obj: GameObject3D) -> Dict[str, object]:
    if hasattr(obj, "editor_spec"):
        return dict(obj.editor_spec)
    renderer = obj.get(MeshRenderer3D)
    if not isinstance(renderer, MeshRenderer3D):
        light = obj.get(Light3D)
        if isinstance(light, Light3D):
            return {
                "name": obj.name, "type": "light",
                "position": [obj.transform.position.x, obj.transform.position.y, obj.transform.position.z],
                "color": list(light.color), "intensity": light.intensity,
                "range": light.range, "light_type": light.kind,
            }
        return {"name": obj.name, "type": "empty"}
    mesh = renderer.mesh
    spec: Dict[str, object] = {
        "name": obj.name,
        "type": "plane" if mesh.name == "plane" else "model",
        "position": [obj.transform.position.x, obj.transform.position.y, obj.transform.position.z],
        "rotation": [obj.transform.rotation.x, obj.transform.rotation.y, obj.transform.rotation.z],
        "scale": [obj.transform.scale.x, obj.transform.scale.y, obj.transform.scale.z],
        "color": list(renderer.material.color),
    }
    collider = obj.get(Collider3D)
    if isinstance(collider, Collider3D):
        spec["collider"] = {"size": [collider.size.x, collider.size.y, collider.size.z], "trigger": collider.is_trigger}
    return spec


def save_scene_file(path: str, scene: Scene3D, camera: Camera3D) -> None:
    camera_position = camera.transform.position
    camera_rotation = camera.transform.rotation
    document = {
        "version": 1,
        "camera": {
            "position": [camera_position.x, camera_position.y, camera_position.z],
            "rotation": [camera_rotation.x, camera_rotation.y, camera_rotation.z],
            "fov": camera.fov, "speed": 4.0,
        },
        "objects": [
            _spec_from_object(obj)
            for obj in scene.objects
            if obj.active and obj is not camera.game_object
        ],
    }
    pathlib.Path(path).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _builder_help() -> str:
    return """\
Commands:
  add box NAME X Y Z SX SY SZ [R G B]       add a solid resizable cube
  add wall NAME X Y Z SX SY SZ [R G B]      add a solid wall/box
  add floor NAME X Y Z SX SZ [R G B]        add a floor plane
  add room NAME X Y Z SX SY SZ              add a room with solid walls
  add model NAME FILE X Y Z [SCALE]         import an OBJ model
  add light NAME X Y Z [point|directional]  add a light
  move NAME X Y Z                            set position
  rotate NAME X Y Z                          set Euler rotation
  resize NAME SX SY SZ                       resize a box
  color NAME R G B                           set material color
  texture NAME FILE                          load PNG or PPM texture
  collider NAME [on|off]                     toggle solid collision
  gravity NAME [on|off]                      add/remove rigidbody gravity
  delete NAME                                remove an object
  list                                        list objects and components
  save [FILE]                                save JSON scene
  play                                        play the current scene in terminal
  help                                        show this help
  quit                                        exit editor
"""


def terminal_builder(path: str, width: int = 320, height: int = 200, columns: int = 100) -> None:
    """Small Unity-like scene authoring shell that saves portable JSON."""
    scene_file = pathlib.Path(path)
    if scene_file.exists():
        scene, camera, controller = load_scene_file(str(scene_file), width, height)
    else:
        scene = Scene3D()
        camera_obj = scene.add(GameObject3D("Player", Vec3(0, 1.55, -4)))
        camera = camera_obj.add(Camera3D())
        controller = camera_obj.add(FirstPersonController3D())
    print("Terminal Scene Builder — type 'help' for commands")
    print(f"Scene: {scene_file}")
    while True:
        try:
            parts = input("scene> ").strip().split()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not parts:
            continue
        command = parts[0].lower()
        try:
            if command in ("quit", "exit"):
                return
            if command == "help":
                print(_builder_help())
            elif command == "list":
                for obj in scene.all_objects():
                    component_names = ",".join(type(component).__name__ for component in obj.components) or "empty"
                    print(f"{obj.name:20} pos=({obj.transform.position.x:.2f},{obj.transform.position.y:.2f},{obj.transform.position.z:.2f}) [{component_names}]")
            elif command == "save":
                save_scene_file(parts[1] if len(parts) > 1 else str(scene_file), scene, camera)
                print("saved")
            elif command == "play":
                runtime = Runtime3D(scene, camera, controller, width, height)
                run_terminal_3d(runtime, columns)
            elif command == "delete" and len(parts) >= 2:
                target = scene.find(parts[1])
                if target and target in scene.objects:
                    scene.objects.remove(target)
                    print("deleted", target.name)
            elif command == "add" and len(parts) >= 3:
                kind, name = parts[1].lower(), parts[2]
                if kind in ("box", "wall"):
                    size = _vec3([float(value) for value in parts[6:9]], Vec3(1, 1, 1))
                    position = _vec3([float(value) for value in parts[3:6]])
                    rgb = _color([float(value) for value in parts[9:12]], (135, 145, 165)) if len(parts) >= 12 else (135, 145, 165)
                    obj = scene.add(GameObject3D(name, position))
                    obj.add(MeshRenderer3D(Mesh.cube(size), Material3D(rgb)))
                    obj.add(Collider3D(size))
                    obj.editor_spec = {"name": name, "type": "box", "position": [position.x, position.y, position.z], "size": [size.x, size.y, size.z], "color": list(rgb), "collider": True}
                    print("added", name)
                elif kind == "floor":
                    position = _vec3([float(value) for value in parts[3:6]])
                    size = Vec3(float(parts[6]), 1, float(parts[7]))
                    rgb = _color([float(value) for value in parts[8:11]], (48, 55, 70)) if len(parts) >= 11 else (48, 55, 70)
                    obj = scene.add(GameObject3D(name, position))
                    obj.add(MeshRenderer3D(Mesh.plane(size.x, size.z), Material3D(rgb)))
                    obj.editor_spec = {"name": name, "type": "floor", "position": [position.x, position.y, position.z], "size": [size.x, 1, size.z], "color": list(rgb)}
                    print("added", name)
                elif kind == "room":
                    position = _vec3([float(value) for value in parts[3:6]])
                    size = _vec3([float(value) for value in parts[6:9]], Vec3(12, 3, 12))
                    create_room_3d(scene, name, position, size)
                    print("added", name)
                elif kind == "model":
                    file_path = pathlib.Path(parts[3])
                    position = _vec3([float(value) for value in parts[4:7]])
                    scale = float(parts[7]) if len(parts) > 7 else 1.0
                    obj = scene.add(GameObject3D(name, position))
                    obj.transform.scale = Vec3(scale, scale, scale)
                    obj.add(MeshRenderer3D(Mesh.from_obj(str(file_path)), Material3D((190, 200, 220))))
                    obj.add(Collider3D(Vec3(1, 1, 1)))
                    obj.editor_spec = {"name": name, "type": "model", "path": str(file_path), "position": [position.x, position.y, position.z], "scale": [scale, scale, scale], "collider": True}
                    print("added", name)
                elif kind == "light":
                    position = _vec3([float(value) for value in parts[3:6]])
                    light_type = parts[6] if len(parts) > 6 else "point"
                    obj = scene.add(GameObject3D(name, position))
                    obj.add(Light3D(light_type, (255, 255, 255), 2.0, 10.0))
                    print("added", name)
            elif command in ("move", "rotate") and len(parts) >= 5:
                target = scene.find(parts[1])
                if not target:
                    print("not found")
                    continue
                value = _vec3([float(part) for part in parts[2:5]])
                if command == "move":
                    target.transform.position = value
                    if hasattr(target, "editor_spec"):
                        target.editor_spec["position"] = [value.x, value.y, value.z]
                else:
                    target.transform.rotation = value
                    if hasattr(target, "editor_spec"):
                        target.editor_spec["rotation"] = [value.x, value.y, value.z]
                print("updated", target.name)
            elif command == "resize" and len(parts) >= 5:
                target = scene.find(parts[1])
                renderer = target.get(MeshRenderer3D) if target else None
                if not target or not isinstance(renderer, MeshRenderer3D) or renderer.mesh.name not in ("cube", "box"):
                    print("resize currently supports box objects")
                    continue
                size = _vec3([float(part) for part in parts[2:5]])
                renderer.mesh = Mesh.cube(size)
                collider = target.get(Collider3D)
                if isinstance(collider, Collider3D):
                    collider.size = size
                if hasattr(target, "editor_spec"):
                    target.editor_spec["size"] = [size.x, size.y, size.z]
                print("resized", target.name)
            elif command == "color" and len(parts) >= 5:
                target = scene.find(parts[1])
                renderer = target.get(MeshRenderer3D) if target else None
                if isinstance(renderer, MeshRenderer3D):
                    renderer.material.color = _color([float(part) for part in parts[2:5]])
                    if hasattr(target, "editor_spec"):
                        target.editor_spec["color"] = list(renderer.material.color)
                    print("colored", target.name)
            elif command == "texture" and len(parts) >= 3:
                target = scene.find(parts[1])
                renderer = target.get(MeshRenderer3D) if target else None
                if isinstance(renderer, MeshRenderer3D):
                    renderer.material.texture = Texture2D.from_file(parts[2])
                    if hasattr(target, "editor_spec"):
                        target.editor_spec["texture"] = parts[2]
                    print("textured", target.name)
            elif command == "collider" and len(parts) >= 2:
                target = scene.find(parts[1])
                if target:
                    collider = target.get(Collider3D)
                    if len(parts) > 2 and parts[2].lower() == "off" and isinstance(collider, Collider3D):
                        collider.enabled = False
                    elif not isinstance(collider, Collider3D):
                        target.add(Collider3D(Vec3(1, 1, 1)))
                    elif isinstance(collider, Collider3D):
                        collider.enabled = True
                    print("collider updated")
            elif command == "gravity" and len(parts) >= 2:
                target = scene.find(parts[1])
                if target:
                    rigidbody = target.get(Rigidbody3D)
                    enabled = len(parts) < 3 or parts[2].lower() == "on"
                    if not isinstance(rigidbody, Rigidbody3D):
                        rigidbody = target.add(Rigidbody3D(use_gravity=enabled))
                    else:
                        rigidbody.enabled = True
                        rigidbody.use_gravity = enabled
                    print("gravity updated")
            else:
                print("unknown command; type help")
        except (ValueError, OSError, json.JSONDecodeError) as error:
            print("error:", error)


class Runtime3D:
    def __init__(self, scene: Scene3D, camera: Camera3D, controller: FirstPersonController3D, width: int, height: int):
        self.scene, self.camera, self.controller = scene, camera, controller
        self.renderer = Renderer3D(width, height)
        self.width, self.height = width, height
        self.running = True
        self.frame: Optional[Frame] = None

    def update(self, delta: float) -> None:
        self.scene.update(min(delta, 0.05))
        self.frame = self.renderer.render(self.scene, self.camera)

    def run_headless(self, path: str) -> None:
        self.update(1.0 / 60.0)
        if self.frame:
            write_ppm(path, self.frame)


def frame_to_ansi(frame: Frame, columns: Optional[int] = None, color: bool = True) -> str:
    """Convert an RGB frame into ANSI true-color half-block terminal art."""
    columns = max(1, min(frame.width, columns or frame.width))
    scale = frame.width / columns
    lines = []
    for output_y in range(0, frame.height, 2):
        cells = []
        for output_x in range(columns):
            x = min(frame.width - 1, int(output_x * scale))
            top = frame.pixel(x, output_y)
            bottom = frame.pixel(x, min(frame.height - 1, output_y + 1))
            if color:
                cells.append(
                    f"\x1b[38;2;{top[0]};{top[1]};{top[2]}m"
                    f"\x1b[48;2;{bottom[0]};{bottom[1]};{bottom[2]}m▀"
                )
            else:
                brightness = sum(top) + sum(bottom)
                cells.append("█" if brightness < 180 else "▓" if brightness < 360 else "░")
        lines.append("".join(cells) + ("\x1b[0m" if color else ""))
    return "\n".join(lines)


def run_terminal_3d(runtime: Runtime3D, columns: int = 100) -> None:
    """Run the 3D runtime directly inside a Unix terminal."""
    import os
    import select
    import termios
    import tty

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("Terminal mode requires an interactive TTY; use --render output.ppm instead.", file=sys.stderr)
        runtime.run_headless("game_engine_3d.ppm")
        return
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    held_until: Dict[str, float] = {}
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\x1b[2J\x1b[?25l")
        sys.stdout.flush()
        last = time.perf_counter()
        while runtime.running:
            now = time.perf_counter()
            delta, last = min(now - last, 0.05), now
            readable, _, _ = select.select([sys.stdin], [], [], 0.001)
            for _ in readable:
                key = os.read(fd, 64).decode("utf-8", "ignore")
                if "\x1b" == key:
                    runtime.running = False
                    break
                key_names = []
                if "\x1b[A" in key:
                    key_names.append("up")
                if "\x1b[B" in key:
                    key_names.append("down")
                if "\x1b[C" in key:
                    key_names.append("right")
                if "\x1b[D" in key:
                    key_names.append("left")
                key_names.extend(character.lower() for character in key if character.lower() in "wasdq")
                for key_name in key_names:
                    if key_name == "q":
                        runtime.running = False
                    else:
                        held_until[key_name] = now + 0.14
            runtime.controller.keys = {key for key, expiry in held_until.items() if expiry > now}
            runtime.update(delta)
            if runtime.frame:
                sys.stdout.write("\x1b[H" + frame_to_ansi(runtime.frame, columns))
                sys.stdout.write("\n\x1b[0mWASD move  arrows turn  Q/Esc quit")
                sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
        sys.stdout.flush()


def run_tk_3d(runtime: Runtime3D) -> None:
    try:
        import tkinter as tk
    except ImportError:
        print("Tk is not available; use --render output.ppm instead.", file=sys.stderr)
        runtime.run_headless("game_engine_3d.ppm")
        return
    root = tk.Tk()
    root.title("Tiny Unity-like 3D Engine")
    canvas = tk.Canvas(root, width=runtime.width, height=runtime.height, highlightthickness=0)
    canvas.pack()
    photo = tk.PhotoImage(width=runtime.width, height=runtime.height)
    canvas.create_image(0, 0, image=photo, anchor="nw")
    canvas.image = photo
    last = time.perf_counter()

    def down(event: object) -> None:
        key = getattr(event, "keysym", "").lower()
        if key == "escape":
            runtime.running = False
            root.destroy()
        runtime.controller.press(key)

    def up(event: object) -> None:
        runtime.controller.release(getattr(event, "keysym", ""))

    root.bind("<KeyPress>", down)
    root.bind("<KeyRelease>", up)
    root.focus_force()

    def tick() -> None:
        nonlocal last
        if not runtime.running:
            return
        now = time.perf_counter()
        delta, last = now - last, now
        runtime.update(delta)
        if runtime.frame:
            for y in range(runtime.height):
                colors = " ".join("#%02x%02x%02x" % color for color in runtime.frame.pixels[y * runtime.width:(y + 1) * runtime.width])
                photo.put("{" + colors + "}", to=(0, y))
        root.after(16, tick)
    tick()
    root.mainloop()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the single-file Tiny Game Engine.")
    parser.add_argument("--render", metavar="PATH", help="render one frame to a PPM image and exit")
    parser.add_argument("--scene", metavar="FILE", help="load a JSON scene file")
    parser.add_argument("--edit", metavar="FILE", help="open the terminal scene builder for a JSON file")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=200)
    parser.add_argument("--demo", choices=("3d", "2.5d"), default="3d", help="demo scene to run")
    parser.add_argument("--terminal", action="store_true", help="run the 3D demo directly in an ANSI terminal")
    parser.add_argument("--columns", type=int, default=100, help="terminal output width")
    args = parser.parse_args(argv)
    if args.width < 64 or args.height < 64:
        parser.error("width and height must be at least 64")
    if args.edit:
        terminal_builder(args.edit, args.width, args.height, args.columns)
        return 0
    if args.scene:
        scene, camera, controller = load_scene_file(args.scene, args.width, args.height)
        runtime = Runtime3D(scene, camera, controller, args.width, args.height)
        selected_demo = "3d"
    elif args.demo == "2.5d":
        engine = Engine(build_demo_world(), args.width, args.height)
        selected_demo = "2.5d"
    else:
        scene, camera, controller = build_unity_demo_scene()
        runtime = Runtime3D(scene, camera, controller, args.width, args.height)
        selected_demo = "3d"
    if args.render:
        if selected_demo == "2.5d":
            engine.run_headless(args.render)
        else:
            runtime.run_headless(args.render)
        print(f"Rendered {args.width}x{args.height} frame to {args.render}")
    else:
        if selected_demo == "2.5d":
            run_tk(engine)
        elif args.terminal:
            run_terminal_3d(runtime, args.columns)
        else:
            run_tk_3d(runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
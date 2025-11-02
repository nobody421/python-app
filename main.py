"""
Minimal Minecraft-like voxel sandbox built with Ursina.

The entire project lives in this single file so it can be packaged with
PyInstaller without additional resources.
"""
from __future__ import annotations

import atexit
import base64
import json
import math
import os
import queue
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy is optional
    np = None  # type: ignore

from perlin_noise import PerlinNoise
from ursina import (
    Audio,
    Button,
    Color,
    Entity,
    Mesh,
    Text,
    Vec2,
    Vec3,
    Ursina,
    application,
    camera,
    destroy,
    held_keys,
    load_texture,
    mouse,
    time as ursina_time,
    window,
)

# ---------------------------------------------------------------------------
# Global configuration and constants
# ---------------------------------------------------------------------------

APP_NAME = "MiniVoxel"
ATLAS_FILE = "atlas.png"
SAVE_NAME = "world.json"

CHUNK_SIZE = 16
CHUNK_HEIGHT = 128
RENDER_RADIUS = 4
MAX_RAYCAST_DISTANCE = 5.5
GRAVITY = Vec3(0, -32, 0)

# Block identifiers
AIR, GRASS, DIRT, STONE, WOOD, LEAVES, SAND, WATER = range(8)

BLOCK_NAMES = {
    GRASS: "Grass",
    DIRT: "Dirt",
    STONE: "Stone",
    WOOD: "Wood",
    LEAVES: "Leaves",
    SAND: "Sand",
    WATER: "Water",
}

# Texture atlas coordinates (u, v) tiles ordered horizontally in atlas.
BLOCK_TILES = {
    GRASS: 0,
    DIRT: 1,
    STONE: 2,
    WOOD: 3,
    LEAVES: 4,
    SAND: 5,
    WATER: 6,
}

HOTBAR_BLOCKS = [GRASS, DIRT, STONE, WOOD, LEAVES, SAND, WATER]

FACE_DIRS = [
    Vec3(0, 0, 1),   # forward
    Vec3(0, 0, -1),  # back
    Vec3(-1, 0, 0),  # left
    Vec3(1, 0, 0),   # right
    Vec3(0, 1, 0),   # top
    Vec3(0, -1, 0),  # bottom
]

FACE_LIGHT = {
    (0, 0, 1): 0.85,
    (0, 0, -1): 0.7,
    (-1, 0, 0): 0.75,
    (1, 0, 0): 0.75,
    (0, 1, 0): 1.0,
    (0, -1, 0): 0.55,
}

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

ATLAS_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAIAAAAAQCAYAAADeWHeIAAAAsklEQVR4nO2YsQ3CMBQFsxBl2giJImMkhZegS0XHCsAEqTKE65QsY0hLBX6RvvG/4mTJpX36PrkZ7m1SuIwn"
    "iRCCxPXcS3Tz4fEmfvD13nO9JYXjlKKCen4NAuRf/rbuIMCigAD7CvDzNECAegTIegoQoA4BsjuABvh/AawjkAlQwAQgAhGACPQugFUE0gAFCGAZgUwAYwGIQOcCEIEIYBqBN"
    "EAhAvAT6FgAItCxAK4j8AUvi5bvj44vLgAAAABJRU5ErkJggg=="
)


def ensure_atlas_texture(path: str = ATLAS_FILE) -> str:
    """Write the embedded texture atlas to disk if it is missing."""
    if os.path.exists(path):
        return path
    data = base64.b64decode(ATLAS_BASE64)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


# ---------------------------------------------------------------------------
# Terrain generation helpers
# ---------------------------------------------------------------------------

@dataclass
class WorldSettings:
    seed: int
    sea_level: int = 60
    chunk_height: int = CHUNK_HEIGHT
    chunk_size: int = CHUNK_SIZE
    render_radius: int = RENDER_RADIUS


class WorldGenerator:
    """Procedural terrain generator backed by layered Perlin noise."""

    def __init__(self, settings: WorldSettings):
        self.settings = settings
        random.seed(settings.seed)
        self.base_noise = PerlinNoise(octaves=4, seed=settings.seed)
        self.detail_noise = PerlinNoise(octaves=8, seed=settings.seed + 13)
        self.biome_noise = PerlinNoise(octaves=2, seed=settings.seed - 7)
        self.tree_noise = PerlinNoise(octaves=3, seed=settings.seed + 101)

    def biome_at(self, x: float, z: float) -> str:
        value = self.biome_noise([x / 512.0, z / 512.0])
        if value < -0.2:
            return "desert"
        if value > 0.25:
            return "forest"
        return "plains"

    def height_at(self, x: float, z: float, biome: str) -> int:
        # Combine two noise layers with biome-dependent modifiers.
        base = self.base_noise([x / 128.0, z / 128.0])
        detail = self.detail_noise([x / 48.0, z / 48.0]) * 0.35
        biome_offset = {"plains": 0.0, "forest": 0.1, "desert": -0.05}[biome]
        h = (base * 18 + detail * 6 + biome_offset * 20) + self.settings.sea_level
        return max(1, min(self.settings.chunk_height - 2, int(h)))

    def tree_candidates(self, cx: int, cz: int) -> Iterable[Tuple[int, int]]:
        # Iterate grid of possible tree positions.
        rng = random.Random((cx * 928371 + cz * 523907) ^ self.settings.seed)
        for local_x in range(1, CHUNK_SIZE - 1):
            for local_z in range(1, CHUNK_SIZE - 1):
                if rng.random() < 0.02:
                    yield local_x, local_z

    def build_chunk(self, cx: int, cz: int) -> "ChunkData":
        size = (CHUNK_SIZE, self.settings.chunk_height, CHUNK_SIZE)
        if np is not None:
            voxels = np.zeros(size, dtype=np.uint8)
        else:
            voxels = [[[AIR for _ in range(CHUNK_SIZE)] for _ in range(self.settings.chunk_height)] for _ in range(CHUNK_SIZE)]

        for lx in range(CHUNK_SIZE):
            world_x = cx * CHUNK_SIZE + lx
            for lz in range(CHUNK_SIZE):
                world_z = cz * CHUNK_SIZE + lz
                biome = self.biome_at(world_x, world_z)
                height = self.height_at(world_x, world_z, biome)
                surface_block = GRASS if biome != "desert" else SAND
                filler_block = DIRT if biome != "desert" else SAND
                for ly in range(self.settings.chunk_height):
                    world_y = ly
                    block = AIR
                    if world_y > height:
                        if world_y <= self.settings.sea_level and biome != "desert":
                            block = WATER
                        else:
                            block = AIR
                    elif world_y == height:
                        block = surface_block
                    elif world_y >= height - 3:
                        block = filler_block
                    else:
                        block = STONE
                    self._set_block(voxels, lx, ly, lz, block)

        # Tree placement for forest biomes
        for lx, lz in self.tree_candidates(cx, cz):
            world_x = cx * CHUNK_SIZE + lx
            world_z = cz * CHUNK_SIZE + lz
            biome = self.biome_at(world_x, world_z)
            if biome != "forest":
                continue
            height = self.height_at(world_x, world_z, biome)
            if height + 6 >= self.settings.chunk_height:
                continue
            # Make sure trunk base exists and is grass/dirt
            base_block = self._get_block(voxels, lx, height, lz)
            if base_block not in (GRASS, DIRT):
                continue
            # Ensure leaves volume is empty
            obstructed = False
            for dy in range(1, 6):
                for ox in range(-2, 3):
                    for oz in range(-2, 3):
                        target = self._get_block_safe(voxels, lx + ox, height + dy, lz + oz)
                        if target not in (AIR, WATER):
                            obstructed = True
                            break
                    if obstructed:
                        break
                if obstructed:
                    break
            if obstructed:
                continue
            # Build trunk
            for dy in range(1, 5):
                self._set_block(voxels, lx, height + dy, lz, WOOD)
            # Leaf blob
            for dy in range(3, 7):
                radius = 2 - max(0, dy - 5)
                for ox in range(-radius, radius + 1):
                    for oz in range(-radius, radius + 1):
                        if abs(ox) + abs(oz) > radius + 1:
                            continue
                        self._set_block(voxels, lx + ox, height + dy, lz + oz, LEAVES)
        return ChunkData(cx, cz, voxels)

    @staticmethod
    def _set_block(voxels, x: int, y: int, z: int, block: int) -> None:
        if np is not None:
            voxels[x, y, z] = block
        else:
            if 0 <= x < CHUNK_SIZE and 0 <= y < CHUNK_HEIGHT and 0 <= z < CHUNK_SIZE:
                voxels[x][y][z] = block

    @staticmethod
    def _get_block(voxels, x: int, y: int, z: int) -> int:
        if np is not None:
            return int(voxels[x, y, z])
        return voxels[x][y][z]

    @staticmethod
    def _get_block_safe(voxels, x: int, y: int, z: int) -> int:
        if not (0 <= x < CHUNK_SIZE and 0 <= y < CHUNK_HEIGHT and 0 <= z < CHUNK_SIZE):
            return AIR
        return WorldGenerator._get_block(voxels, x, y, z)


# ---------------------------------------------------------------------------
# Chunk data / mesh
# ---------------------------------------------------------------------------

@dataclass
class ChunkData:
    cx: int
    cz: int
    voxels: Any  # numpy array or nested list

    def copy(self) -> "ChunkData":
        if np is not None:
            return ChunkData(self.cx, self.cz, self.voxels.copy())
        # Deep copy for list fallback
        voxels = [[[self.voxels[x][y][z] for z in range(CHUNK_SIZE)]
                   for y in range(CHUNK_HEIGHT)]
                  for x in range(CHUNK_SIZE)]
        return ChunkData(self.cx, self.cz, voxels)


class Chunk(Entity):
    def __init__(self, data: ChunkData, atlas: str):
        super().__init__()
        self.cx = data.cx
        self.cz = data.cz
        self.data = data
        self.texture = load_texture(atlas)
        self.dirty = True
        self.model = Mesh(
            vertices=[],
            triangles=[],
            uvs=[],
            normals=[],
            colors=[],
            mode='triangle',
        )
        self._apply_transform()

    def _apply_transform(self) -> None:
        self.position = Vec3(self.cx * CHUNK_SIZE, 0, self.cz * CHUNK_SIZE)

    def set_block(self, x: int, y: int, z: int, block: int) -> None:
        if np is not None:
            self.data.voxels[x, y, z] = block
        else:
            self.data.voxels[x][y][z] = block
        self.dirty = True

    def get_block(self, x: int, y: int, z: int) -> int:
        if not (0 <= x < CHUNK_SIZE and 0 <= y < CHUNK_HEIGHT and 0 <= z < CHUNK_SIZE):
            return AIR
        if np is not None:
            return int(self.data.voxels[x, y, z])
        return self.data.voxels[x][y][z]

    def rebuild(self) -> None:
        if not self.dirty:
            return
        self.dirty = False
        vertices: List[Vec3] = []
        uvs: List[Vec2] = []
        colors: List[Color] = []
        triangles: List[int] = []
        normals: List[Vec3] = []
        atlas_tiles = 8  # width in tiles
        tile_size = 1.0 / atlas_tiles
        index = 0
        for x in range(CHUNK_SIZE):
            for y in range(CHUNK_HEIGHT):
                for z in range(CHUNK_SIZE):
                    block = self.get_block(x, y, z)
                    if block == AIR:
                        continue
                    tile_index = BLOCK_TILES.get(block, 0)
                    u_base = tile_index * tile_size
                    for direction in FACE_DIRS:
                        nx, ny, nz = int(direction.x), int(direction.y), int(direction.z)
                        neighbor = self.get_block(x + nx, y + ny, z + nz)
                        if neighbor != AIR:
                            if block == WATER and neighbor == WATER:
                                continue
                            if block == LEAVES and neighbor == LEAVES and random.random() > 0.25:
                                continue
                            if block not in (LEAVES, WATER):
                                continue
                        light = FACE_LIGHT[(nx, ny, nz)]
                        face_vertices = self._face_vertices(x, y, z, direction)
                        vertices.extend(face_vertices)
                        normals.extend([direction] * 4)
                        # Basic UVs per face (no rotation)
                        uvs.extend([
                            Vec2(u_base, 0),
                            Vec2(u_base + tile_size, 0),
                            Vec2(u_base + tile_size, 1),
                            Vec2(u_base, 1),
                        ])
                        shade = 0.5 + light * 0.5
                        alpha = 1.0
                        if block == LEAVES:
                            alpha = 0.8
                        elif block == WATER:
                            alpha = 0.7
                        colors.extend([Color(shade, shade, shade, alpha)] * 4)
                        triangles.extend([
                            index, index + 1, index + 2,
                            index, index + 2, index + 3,
                        ])
                        index += 4
        self.model = Mesh(
            vertices=vertices,
            triangles=triangles,
            uvs=uvs,
            normals=normals,
            colors=colors,
            mode='triangle',
            static=True,
        )

    @staticmethod
    def _face_vertices(x: int, y: int, z: int, normal: Vec3) -> List[Vec3]:
        ox, oy, oz = x, y, z
        if normal == Vec3(0, 0, 1):
            pts = [
                Vec3(ox, oy, oz + 1),
                Vec3(ox + 1, oy, oz + 1),
                Vec3(ox + 1, oy + 1, oz + 1),
                Vec3(ox, oy + 1, oz + 1),
            ]
        elif normal == Vec3(0, 0, -1):
            pts = [
                Vec3(ox + 1, oy, oz),
                Vec3(ox, oy, oz),
                Vec3(ox, oy + 1, oz),
                Vec3(ox + 1, oy + 1, oz),
            ]
        elif normal == Vec3(-1, 0, 0):
            pts = [
                Vec3(ox, oy, oz),
                Vec3(ox, oy, oz + 1),
                Vec3(ox, oy + 1, oz + 1),
                Vec3(ox, oy + 1, oz),
            ]
        elif normal == Vec3(1, 0, 0):
            pts = [
                Vec3(ox + 1, oy, oz + 1),
                Vec3(ox + 1, oy, oz),
                Vec3(ox + 1, oy + 1, oz),
                Vec3(ox + 1, oy + 1, oz + 1),
            ]
        elif normal == Vec3(0, 1, 0):
            pts = [
                Vec3(ox, oy + 1, oz + 1),
                Vec3(ox + 1, oy + 1, oz + 1),
                Vec3(ox + 1, oy + 1, oz),
                Vec3(ox, oy + 1, oz),
            ]
        else:
            pts = [
                Vec3(ox, oy, oz),
                Vec3(ox + 1, oy, oz),
                Vec3(ox + 1, oy, oz + 1),
                Vec3(ox, oy, oz + 1),
            ]
        return pts


# ---------------------------------------------------------------------------
# Chunk manager and world storage
# ---------------------------------------------------------------------------

class ChunkManager:
    def __init__(self, generator: WorldGenerator, atlas_path: str):
        self.generator = generator
        self.atlas_path = atlas_path
        self.loaded: Dict[Tuple[int, int], Chunk] = {}
        self.chunk_entities: Dict[Tuple[int, int], Chunk] = {}
        self.modified_chunks: Dict[Tuple[int, int], Dict[Tuple[int, int, int], int]] = {}
        self.gen_queue: "queue.Queue[Tuple[int, int]]" = queue.Queue()
        self.result_queue: "queue.Queue[ChunkData]" = queue.Queue()
        self.pending: Set[Tuple[int, int]] = set()
        self._stop = False
        self.workers: List[threading.Thread] = []
        self._start_workers()

    def _start_workers(self, count: int = 2) -> None:
        for i in range(count):
            thread = threading.Thread(target=self._worker_loop, name=f"ChunkWorker-{i}", daemon=True)
            thread.start()
            self.workers.append(thread)

    def _worker_loop(self) -> None:
        while not self._stop:
            try:
                cx, cz = self.gen_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            data = self.generator.build_chunk(cx, cz)
            self.gen_queue.task_done()
            self.result_queue.put(data)

    def stop(self) -> None:
        self._stop = True

    def request_chunk(self, cx: int, cz: int) -> None:
        if (cx, cz) in self.loaded or (cx, cz) in self.pending:
            return
        self.pending.add((cx, cz))
        self.gen_queue.put((cx, cz))

    def update(self, player_position: Vec3) -> None:
        px = int(math.floor(player_position.x / CHUNK_SIZE))
        pz = int(math.floor(player_position.z / CHUNK_SIZE))
        radius = self.generator.settings.render_radius
        # Enqueue required chunks
        for cx in range(px - radius, px + radius + 1):
            for cz in range(pz - radius, pz + radius + 1):
                if (cx, cz) not in self.loaded:
                    self.request_chunk(cx, cz)
        # Unload chunks far away
        to_unload = []
        for (cx, cz), chunk in self.loaded.items():
            if abs(cx - px) > radius + 1 or abs(cz - pz) > radius + 1:
                to_unload.append((cx, cz))
        for key in to_unload:
            chunk = self.loaded.pop(key)
            destroy(chunk)
            self.chunk_entities.pop(key, None)
        # Process generated chunks
        while True:
            try:
                data = self.result_queue.get_nowait()
            except queue.Empty:
                break
            self.pending.discard((data.cx, data.cz))
            if abs(data.cx - px) > radius + 1 or abs(data.cz - pz) > radius + 1:
                self.result_queue.task_done()
                continue
            chunk = Chunk(data, self.atlas_path)
            chunk.rebuild()
            self.loaded[(data.cx, data.cz)] = chunk
            self.chunk_entities[(data.cx, data.cz)] = chunk
            # Apply saved modifications immediately
            diff = self.modified_chunks.get((data.cx, data.cz))
            if diff:
                for (lx, ly, lz), block in diff.items():
                    chunk.set_block(lx, ly, lz, block)
                chunk.rebuild()
            self.result_queue.task_done()

    # ------------------------------------------------------------------
    # Block access helpers
    # ------------------------------------------------------------------
    def world_to_local(self, position: Vec3) -> Tuple[Tuple[int, int], Tuple[int, int, int]]:
        cx = math.floor(position.x / CHUNK_SIZE)
        cz = math.floor(position.z / CHUNK_SIZE)
        lx = int(position.x - cx * CHUNK_SIZE)
        lz = int(position.z - cz * CHUNK_SIZE)
        ly = int(position.y)
        return (cx, cz), (lx, ly, lz)

    def get_block(self, x: int, y: int, z: int) -> int:
        cx, lx = divmod(x, CHUNK_SIZE)
        cz, lz = divmod(z, CHUNK_SIZE)
        chunk = self.loaded.get((cx, cz))
        if chunk is None or not (0 <= y < CHUNK_HEIGHT):
            return AIR
        return chunk.get_block(lx, y, lz)

    def set_block(self, x: int, y: int, z: int, block: int) -> None:
        if not (0 <= y < CHUNK_HEIGHT):
            return
        cx, lx = divmod(x, CHUNK_SIZE)
        cz, lz = divmod(z, CHUNK_SIZE)
        chunk = self.loaded.get((cx, cz))
        if chunk is None:
            return
        chunk.set_block(lx, y, lz, block)
        chunk.rebuild()
        self.modified_chunks.setdefault((cx, cz), {})[(lx, y, lz)] = block

    def chunks_in_frustum(self) -> int:
        # Placeholder: Ursina frustum culling handled by engine; we just return loaded count.
        return len(self.loaded)

    def triangle_count(self) -> int:
        total = 0
        for chunk in self.loaded.values():
            tris = getattr(chunk.model, 'triangles', [])
            total += len(tris) // 3
        return total


# ---------------------------------------------------------------------------
# Ray casting for block interaction
# ---------------------------------------------------------------------------

@dataclass
class RaycastHit:
    position: Vec3
    normal: Vec3
    block: int


def voxel_raycast(origin: Vec3, direction: Vec3, max_distance: float, world: ChunkManager) -> Optional[RaycastHit]:
    direction = direction.normalized()
    x, y, z = origin.x, origin.y, origin.z
    step = direction * 0.1
    distance = 0.0
    while distance < max_distance:
        block = world.get_block(int(math.floor(x)), int(math.floor(y)), int(math.floor(z)))
        if block != AIR:
            normal = Vec3(0, 0, 0)
            # Estimate normal by checking neighbors
            for dx, dy, dz in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
                if world.get_block(int(math.floor(x + dx*0.5)), int(math.floor(y + dy*0.5)), int(math.floor(z + dz*0.5))) == AIR:
                    normal = Vec3(-dx, -dy, -dz)
                    break
            if normal == Vec3(0, 0, 0):
                comps = [
                    (abs(direction.x), Vec3(-math.copysign(1, direction.x), 0, 0) if abs(direction.x) > 1e-3 else Vec3(0, 0, 0)),
                    (abs(direction.y), Vec3(0, -math.copysign(1, direction.y), 0) if abs(direction.y) > 1e-3 else Vec3(0, 0, 0)),
                    (abs(direction.z), Vec3(0, 0, -math.copysign(1, direction.z)) if abs(direction.z) > 1e-3 else Vec3(0, 0, 0)),
                ]
                comps.sort(key=lambda item: item[0], reverse=True)
                for _, vec in comps:
                    if vec != Vec3(0, 0, 0):
                        normal = vec
                        break
                if normal == Vec3(0, 0, 0):
                    normal = Vec3(0, 1, 0)
            return RaycastHit(Vec3(math.floor(x), math.floor(y), math.floor(z)), normal, block)
        x += step.x
        y += step.y
        z += step.z
        distance += step.length()
    return None


# ---------------------------------------------------------------------------
# Player controller
# ---------------------------------------------------------------------------

class Player(Entity):
    def __init__(self, world: ChunkManager):
        super().__init__()
        self.world = world
        self.speed = 6.0
        self.sprint_speed = 11.0
        self.jump_force = 9.5
        self.camera_height = 1.7
        self.gravity = GRAVITY
        self.velocity = Vec3(0, 0, 0)
        self.collider = Vec3(0.4, 1.8, 0.4)
        camera.parent = self
        camera.position = Vec3(0, self.camera_height, 0)
        camera.rotation = Vec3(0, 0, 0)
        self.position = Vec3(0, 80, 0)
        window.exit_button.visible = False
        mouse.locked = True
        mouse.visible = False

    def update(self):  # called by Ursina every frame
        dt = ursina_time.dt
        self._apply_gravity(dt)
        self._handle_input(dt)
        self._move(dt)

    def _apply_gravity(self, dt: float) -> None:
        self.velocity += self.gravity * dt

    def _handle_input(self, dt: float) -> None:
        forward = self.forward
        forward.y = 0
        forward = forward.normalized()
        right = self.right
        right.y = 0
        right = right.normalized()
        move = Vec3(0, 0, 0)
        if held_keys['w']:
            move += forward
        if held_keys['s']:
            move -= forward
        if held_keys['a']:
            move -= right
        if held_keys['d']:
            move += right
        speed = self.sprint_speed if held_keys.get('shift') else self.speed
        if move.length() > 0:
            move = move.normalized() * speed
        self.velocity.x = move.x
        self.velocity.z = move.z
        if held_keys['space'] and self._is_grounded():
            self.velocity.y = self.jump_force

    def _move(self, dt: float) -> None:
        step = self.velocity * dt
        self.position += Vec3(step.x, 0, 0)
        self._resolve_collisions(axis='x')
        self.position += Vec3(0, step.y, 0)
        self._resolve_collisions(axis='y')
        self.position += Vec3(0, 0, step.z)
        self._resolve_collisions(axis='z')

    def _is_grounded(self) -> bool:
        foot_pos = self.position + Vec3(0, -self.collider.y / 2 - 0.1, 0)
        block = self.world.get_block(int(math.floor(foot_pos.x)), int(math.floor(foot_pos.y)), int(math.floor(foot_pos.z)))
        return block != AIR

    def _resolve_collisions(self, axis: str) -> None:
        half = self.collider / 2
        min_corner = self.position - Vec3(half.x, half.y, half.z)
        max_corner = self.position + Vec3(half.x, half.y, half.z)
        x_range = range(int(math.floor(min_corner.x)), int(math.floor(max_corner.x)) + 1)
        y_range = range(int(math.floor(min_corner.y)), int(math.floor(max_corner.y)) + 1)
        z_range = range(int(math.floor(min_corner.z)), int(math.floor(max_corner.z)) + 1)
        for x in x_range:
            for y in y_range:
                for z in z_range:
                    if self.world.get_block(x, y, z) == AIR:
                        continue
                    block_min = Vec3(x, y, z)
                    block_max = Vec3(x + 1, y + 1, z + 1)
                    if (max_corner.x > block_min.x and min_corner.x < block_max.x and
                            max_corner.y > block_min.y and min_corner.y < block_max.y and
                            max_corner.z > block_min.z and min_corner.z < block_max.z):
                        if axis == 'x':
                            if self.velocity.x > 0:
                                self.position.x = block_min.x - half.x
                            elif self.velocity.x < 0:
                                self.position.x = block_max.x + half.x
                            self.velocity.x = 0
                        elif axis == 'y':
                            if self.velocity.y > 0:
                                self.position.y = block_min.y - half.y
                            else:
                                self.position.y = block_max.y + half.y
                            self.velocity.y = 0
                        elif axis == 'z':
                            if self.velocity.z > 0:
                                self.position.z = block_min.z - half.z
                            elif self.velocity.z < 0:
                                self.position.z = block_max.z + half.z
                            self.velocity.z = 0


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

class HUD:
    def __init__(self, player: Player):
        self.player = player
        self.crosshair = Text(
            text='+',
            color=Color.white,
            scale=2,
            origin=(0, 0),
            position=(0, 0),
            parent=camera.ui,
        )
        self.hotbar: List[Button] = []
        for i, block in enumerate(HOTBAR_BLOCKS):
            btn = Button(
                text=str(i + 1),
                scale=(0.05, 0.05),
                position=(-0.35 + i * 0.06, -0.45),
                color=Color(0, 0, 0, 0.4),
                highlight_color=Color(0.8, 0.8, 0.8, 0.4),
                parent=camera.ui,
            )
            btn.tooltip = Text(text=BLOCK_NAMES.get(block, "Unknown"), parent=camera.ui)
            self.hotbar.append(btn)
        self.selection = 0
        self.set_selection(0)
        self.fps_text = Text(text='', position=(-0.88, 0.45), origin=(0, 0), parent=camera.ui)
        self.chunk_text = Text(text='', position=(-0.88, 0.4), origin=(0, 0), parent=camera.ui)

    def set_selection(self, index: int) -> None:
        index = max(0, min(index, len(self.hotbar) - 1))
        for i, btn in enumerate(self.hotbar):
            btn.color = Color(0, 0, 0, 0.4)
            if i == index:
                btn.color = Color(0.4, 0.7, 0.9, 0.7)
        self.selection = index

    def update(self, chunk_manager: ChunkManager) -> None:
        self.fps_text.text = f"FPS: {ursina_time.fps:0.0f}"
        self.chunk_text.text = (
            f"Chunks: {len(chunk_manager.loaded)}  "
            f"Tris: {chunk_manager.triangle_count()}"
        )


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------

def get_save_folder() -> str:
    root = os.path.join(os.path.expanduser('~'), f'.{APP_NAME.lower()}')
    os.makedirs(root, exist_ok=True)
    return root


def load_save_data(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf8') as fh:
            return json.load(fh)
    except Exception:
        return None


def save_world(path: str, settings: WorldSettings, player: Player, chunk_manager: ChunkManager) -> None:
    data = {
        'seed': settings.seed,
        'player': {
            'position': [player.position.x, player.position.y, player.position.z],
            'rotation': [camera.rotation_x, camera.rotation_y, camera.rotation_z],
        },
        'modified_chunks': {
            f"{cx},{cz}": [
                {'pos': [lx, ly, lz], 'block': block}
                for (lx, ly, lz), block in diff.items()
            ]
            for (cx, cz), diff in chunk_manager.modified_chunks.items()
        },
    }
    with open(path, 'w', encoding='utf8') as fh:
        json.dump(data, fh, indent=2)


def apply_world_save(data: dict, player: Player, chunk_manager: ChunkManager) -> None:
    if not data:
        return
    player.position = Vec3(*data.get('player', {}).get('position', [0, 90, 0]))
    pr = data.get('player', {}).get('rotation', [0, 0, 0])
    camera.rotation_x, camera.rotation_y, camera.rotation_z = pr
    modified = {}
    for key, blocks in data.get('modified_chunks', {}).items():
        cx, cz = map(int, key.split(','))
        entries = {}
        for entry in blocks:
            lx, ly, lz = entry['pos']
            entries[(lx, ly, lz)] = entry['block']
        modified[(cx, cz)] = entries
    chunk_manager.modified_chunks = modified


# ---------------------------------------------------------------------------
# Main application bootstrap
# ---------------------------------------------------------------------------

class Game:
    def __init__(self):
        ensure_atlas_texture()
        window.title = APP_NAME
        window.fps_counter.enabled = False
        settings = WorldSettings(seed=random.randint(0, 1_000_000))
        self.settings = settings
        self.generator = WorldGenerator(settings)
        self.chunk_manager = ChunkManager(self.generator, ATLAS_FILE)
        self.player = Player(self.chunk_manager)
        self.hud = HUD(self.player)
        self.selected_block = HOTBAR_BLOCKS[0]
        self.last_save_time = time.time()
        self.save_path = os.path.join(get_save_folder(), SAVE_NAME)
        self._is_shutdown = False
        self._load_or_create_world()
        atexit.register(self.shutdown)

    def _load_or_create_world(self) -> None:
        data = load_save_data(self.save_path)
        if data:
            self.settings.seed = data.get('seed', self.settings.seed)
            self.generator = WorldGenerator(self.settings)
            self.chunk_manager.generator = self.generator
            apply_world_save(data, self.player, self.chunk_manager)
        else:
            # Immediately save the world seed for deterministic generation
            save_world(self.save_path, self.settings, self.player, self.chunk_manager)

    def handle_input(self, key: str) -> None:
        if key == 'escape':
            self._save_and_exit()
        elif key == 'left mouse down':
            self.break_block()
        elif key == 'right mouse down':
            self.place_block()
        elif key == 'f5':
            self.manual_save()
        elif key == 'p':
            window.screenshot(name=f"{APP_NAME.lower()}_{int(time.time())}.png")
        elif key in [str(i) for i in range(1, len(HOTBAR_BLOCKS) + 1)]:
            index = int(key) - 1
            self.hud.set_selection(index)
            self.selected_block = HOTBAR_BLOCKS[index]

    def break_block(self) -> None:
        hit = voxel_raycast(camera.world_position, camera.forward, MAX_RAYCAST_DISTANCE, self.chunk_manager)
        if hit and hit.block not in (WATER,):
            x, y, z = int(hit.position.x), int(hit.position.y), int(hit.position.z)
            self.chunk_manager.set_block(x, y, z, AIR)
            Audio('assets/punch.ogg', pitch=1.0, volume=0.2, auto_destroy=True) if os.path.exists('assets/punch.ogg') else None

    def place_block(self) -> None:
        hit = voxel_raycast(camera.world_position, camera.forward, MAX_RAYCAST_DISTANCE, self.chunk_manager)
        if not hit:
            return
        normal = Vec3(round(hit.normal.x), round(hit.normal.y), round(hit.normal.z))
        target = hit.position + normal
        x, y, z = int(target.x), int(target.y), int(target.z)
        if self.chunk_manager.get_block(x, y, z) != AIR:
            return
        player_pos = self.player.position
        if (player_pos.x - 0.6 <= x <= player_pos.x + 0.6 and
                player_pos.y - 0.1 <= y <= player_pos.y + self.player.collider.y and
                player_pos.z - 0.6 <= z <= player_pos.z + 0.6):
            return
        self.chunk_manager.set_block(x, y, z, self.selected_block)

    def manual_save(self) -> None:
        save_world(self.save_path, self.settings, self.player, self.chunk_manager)
        print('World saved.')

    def _save_and_exit(self) -> None:
        self.shutdown()
        application.quit()  # type: ignore

    def update(self) -> None:
        self.chunk_manager.update(self.player.position)
        self.hud.update(self.chunk_manager)
        # Auto save every 60 seconds
        if time.time() - self.last_save_time > 60:
            save_world(self.save_path, self.settings, self.player, self.chunk_manager)
            self.last_save_time = time.time()

    def shutdown(self) -> None:
        if self._is_shutdown:
            return
        self._is_shutdown = True
        save_world(self.save_path, self.settings, self.player, self.chunk_manager)
        self.chunk_manager.stop()
        mouse.visible = True
        mouse.locked = False


# Entry point
if __name__ == '__main__':
    ensure_atlas_texture()
    app = Ursina()
    game = Game()

    def update():
        game.update()

    def input(key):
        game.handle_input(key)

    app.run()

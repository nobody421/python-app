"""Minimal Minecraft-like voxel sandbox built with Ursina.

This single-file module provides chunked procedural terrain, block editing,
UI overlays, saving/loading, and a basic threaded chunk pipeline.

Run with:
    pip install ursina perlin-noise numpy
    python main.py
"""
from __future__ import annotations

import base64
import json
import math
import queue
import random
import threading
import time as pytime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from perlin_noise import PerlinNoise
from ursina import (
    Button,
    Entity,
    Mesh,
    Text,
    Texture,
    Vec3,
    application,
    camera,
    color,
    destroy,
    held_keys,
    load_texture,
    mouse,
    scene,
    time,
    window,
)

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

CHUNK_SIZE_X = 16
CHUNK_SIZE_Z = 16
CHUNK_SIZE_Y = 128
RENDER_RADIUS = 4  # chunk radius around the player
MAX_RAYCAST_DISTANCE = 5.2
GRAVITY = 40.0
JUMP_VELOCITY = 9.5
WALK_SPEED = 6.0
SPRINT_SPEED = 10.0
PLAYER_HEIGHT = 1.8
PLAYER_RADIUS = 0.35

DATA_FOLDER = Path.home() / ".minimal_voxel"
SAVE_FILE = DATA_FOLDER / "save.json"

# ---------------------------------------------------------------------------
# Block definitions and helper lookups
# ---------------------------------------------------------------------------

AIR = 0
GRASS = 1
DIRT = 2
STONE = 3
WOOD = 4
LEAVES = 5
SAND = 6
WATER = 7
BEDROCK = 8

BLOCK_NAMES = {
    GRASS: "Grass",
    DIRT: "Dirt",
    STONE: "Stone",
    WOOD: "Wood",
    LEAVES: "Leaves",
    SAND: "Sand",
    WATER: "Water",
}

# Ordered list used by hotbar selection (numbers 1-7)
HOTBAR_BLOCKS = [GRASS, DIRT, STONE, WOOD, LEAVES, SAND, WATER]

# Map block IDs to texture indices within the atlas
BLOCK_UV_INDEX = {
    GRASS: 0,
    DIRT: 1,
    STONE: 2,
    WOOD: 3,
    LEAVES: 4,
    SAND: 5,
    WATER: 6,
    BEDROCK: 2,
}

# Simple per-face light factors to fake ambient occlusion / lambert shading
FACE_LIGHT = {
    (1, 0, 0): 0.9,
    (-1, 0, 0): 0.8,
    (0, 1, 0): 1.0,
    (0, -1, 0): 0.6,
    (0, 0, 1): 0.95,
    (0, 0, -1): 0.7,
}

# Texture atlas handling -----------------------------------------------------

_ATLAS_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAIAAAAAQCAYAAADeWHeIAAAA40lEQVR4nO2VMQoCMRREv3sAa2svYLWV6DnsLPUU3kMQrL2G4AEsvIi1/LESV1jdxBGyMdP95pGfTJg3"
    "WO5rADAA5u4WO08v42imOV9HNcXPb2eKP82GFH9cbyl+dVhQ/G4zofiKgR+z+Hz5KuflxfN8xcDuTh0uPj0vBRTOSwGF81IAxXOPn35/KYAKH7CM95cCfhC+Zbq/FEDw"
    "z/DdLcP9pQCCfw0fUkDel0dUhbeFLwUkrzAm/PAKbw9fCujJL/42fARV+Pvww/g+3r9oBcRUeFf4UkDyCmPC/1zh3eH/gwLuwdGaInuBWc0AAAAASUVORK5CYII="
)


def ensure_atlas() -> Texture:
    """Ensure the default texture atlas exists on disk and return a texture."""
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    atlas_path = DATA_FOLDER / "atlas.png"
    if not atlas_path.exists():
        atlas_path.write_bytes(base64.b64decode(_ATLAS_B64))
    return load_texture(str(atlas_path))


# ---------------------------------------------------------------------------
# Noise helpers
# ---------------------------------------------------------------------------

class WorldNoise:
    """Encapsulates the layered Perlin noise functions for height and biomes."""

    def __init__(self, seed: int):
        rng = random.Random(seed)
        self.height_noise = PerlinNoise(octaves=4, seed=rng.randint(0, 1_000_000))
        self.ridge_noise = PerlinNoise(octaves=2, seed=rng.randint(0, 1_000_000))
        self.biome_noise = PerlinNoise(octaves=1, seed=rng.randint(0, 1_000_000))
        self.tree_noise = PerlinNoise(octaves=2, seed=rng.randint(0, 1_000_000))

    def biome(self, x: float, z: float) -> str:
        v = self.biome_noise([x / 128.0, z / 128.0])
        if v < -0.2:
            return "desert"
        if v < 0.25:
            return "plains"
        return "forest"

    def height(self, x: float, z: float, biome: str) -> int:
        base = self.height_noise([x / 64.0, z / 64.0])
        ridge = abs(self.ridge_noise([x / 32.0, z / 32.0]))
        h = base * 18 + ridge * 8
        if biome == "desert":
            h += 2
        elif biome == "forest":
            h += 4
        return int(50 + h)

    def tree_chance(self, x: int, z: int) -> float:
        value = self.tree_noise([x / 20.0, z / 20.0])
        return max(0.0, value)


# ---------------------------------------------------------------------------
# Chunk representation
# ---------------------------------------------------------------------------

VoxelArray = np.ndarray


class Chunk:
    """Represents a voxel chunk and caches its mesh."""

    def __init__(self, coord: Tuple[int, int], voxels: VoxelArray):
        self.coord = coord  # chunk coordinate (cx, cz)
        self.voxels = voxels
        self.dirty = True
        self.entity: Optional[Entity] = None
        self.vertex_count = 0

    # Neighbor lookups --------------------------------------------------
    def get_block(self, x: int, y: int, z: int) -> int:
        if 0 <= x < CHUNK_SIZE_X and 0 <= y < CHUNK_SIZE_Y and 0 <= z < CHUNK_SIZE_Z:
            return int(self.voxels[x, y, z])
        return AIR

    # Mesh building -----------------------------------------------------
    def build_mesh(self, texture: Texture) -> Entity:
        vertices: List[Tuple[float, float, float]] = []
        uvs: List[Tuple[float, float]] = []
        colors: List[Tuple[float, float, float, float]] = []
        triangles: List[Tuple[int, int, int]] = []

        atlas_tile_size = 1 / 8  # eight tiles packed horizontally

        def append_face(px: float, py: float, pz: float, normal: Tuple[int, int, int], block: int):
            light = FACE_LIGHT[normal]
            nx, ny, nz = normal
            # Determine UV offset based on block id
            block_index = BLOCK_UV_INDEX.get(block, 0)
            u0 = block_index * atlas_tile_size
            u1 = u0 + atlas_tile_size
            v0 = 0.0
            v1 = 1.0
            base_idx = len(vertices)
            if normal == (0, 1, 0):
                quad = [
                    (px, py, pz),
                    (px + 1, py, pz),
                    (px + 1, py, pz + 1),
                    (px, py, pz + 1),
                ]
            elif normal == (0, -1, 0):
                quad = [
                    (px, py, pz),
                    (px + 1, py, pz),
                    (px + 1, py, pz + 1),
                    (px, py, pz + 1),
                ][::-1]
            elif normal == (1, 0, 0):
                quad = [
                    (px + 1, py, pz),
                    (px + 1, py + 1, pz),
                    (px + 1, py + 1, pz + 1),
                    (px + 1, py, pz + 1),
                ]
            elif normal == (-1, 0, 0):
                quad = [
                    (px, py, pz),
                    (px, py, pz + 1),
                    (px, py + 1, pz + 1),
                    (px, py + 1, pz),
                ]
            elif normal == (0, 0, 1):
                quad = [
                    (px, py, pz + 1),
                    (px + 1, py, pz + 1),
                    (px + 1, py + 1, pz + 1),
                    (px, py + 1, pz + 1),
                ]
            else:  # (0, 0, -1)
                quad = [
                    (px, py, pz),
                    (px + 1, py, pz),
                    (px + 1, py + 1, pz),
                    (px, py + 1, pz),
                ][::-1]
            vertices.extend(quad)
            uvs.extend([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
            color_value = (light, light, light, 1.0)
            colors.extend([color_value] * 4)
            triangles.extend(
                [
                    (base_idx, base_idx + 1, base_idx + 2),
                    (base_idx, base_idx + 2, base_idx + 3),
                ]
            )

        # Iterate through voxels and add faces where neighbors are air
        for x in range(CHUNK_SIZE_X):
            for y in range(CHUNK_SIZE_Y):
                for z in range(CHUNK_SIZE_Z):
                    block = int(self.voxels[x, y, z])
                    if block == AIR:
                        continue
                    wx, wy, wz = x, y, z
                    # Top and bottom
                    if y == CHUNK_SIZE_Y - 1 or self.voxels[x, y + 1, z] == AIR:
                        append_face(wx, wy + 1, wz, (0, 1, 0), block)
                    if y == 0 or self.voxels[x, y - 1, z] == AIR:
                        append_face(wx, wy, wz, (0, -1, 0), block)
                    # X axis
                    if x == CHUNK_SIZE_X - 1 or self.voxels[x + 1, y, z] == AIR:
                        append_face(wx, wy, wz, (1, 0, 0), block)
                    if x == 0 or self.voxels[x - 1, y, z] == AIR:
                        append_face(wx, wy, wz, (-1, 0, 0), block)
                    # Z axis
                    if z == CHUNK_SIZE_Z - 1 or self.voxels[x, y, z + 1] == AIR:
                        append_face(wx, wy, wz, (0, 0, 1), block)
                    if z == 0 or self.voxels[x, y, z - 1] == AIR:
                        append_face(wx, wy, wz, (0, 0, -1), block)

        mesh = Mesh(
            vertices=vertices,
            triangles=triangles,
            uvs=uvs,
            colors=colors,
            mode="triangle",
            static=True,
        )
        entity = Entity(model=mesh, texture=texture, collider=None)
        entity.position = Vec3(
            self.coord[0] * CHUNK_SIZE_X, 0, self.coord[1] * CHUNK_SIZE_Z
        )
        self.vertex_count = len(vertices)
        self.entity = entity
        self.dirty = False
        return entity


# ---------------------------------------------------------------------------
# Chunk generation & management
# ---------------------------------------------------------------------------


def _generate_chunk_data(
    coord: Tuple[int, int], seed: int, noise: Optional[WorldNoise] = None
) -> VoxelArray:
    cx, cz = coord
    noise = noise or WorldNoise(seed)
    voxels = np.zeros((CHUNK_SIZE_X, CHUNK_SIZE_Y, CHUNK_SIZE_Z), dtype=np.uint8)
    base_x = cx * CHUNK_SIZE_X
    base_z = cz * CHUNK_SIZE_Z

    # Precompute heights & biome map for this chunk
    heights = np.zeros((CHUNK_SIZE_X, CHUNK_SIZE_Z), dtype=np.int32)
    biomes: List[List[str]] = [["plains" for _ in range(CHUNK_SIZE_Z)] for _ in range(CHUNK_SIZE_X)]
    for x in range(CHUNK_SIZE_X):
        for z in range(CHUNK_SIZE_Z):
            world_x = base_x + x
            world_z = base_z + z
            biome = noise.biome(world_x, world_z)
            biomes[x][z] = biome
            h = noise.height(world_x, world_z, biome)
            heights[x, z] = int(max(1, min(CHUNK_SIZE_Y - 1, h)))

    water_level = 48

    # Fill terrain
    for x in range(CHUNK_SIZE_X):
        for z in range(CHUNK_SIZE_Z):
            biome = biomes[x][z]
            surface = heights[x, z]
            for y in range(surface + 1):
                if y == surface:
                    block = GRASS
                    if biome == "desert":
                        block = SAND
                    elif surface < water_level - 2:
                        block = SAND
                    voxels[x, y, z] = block
                elif y >= surface - 3:
                    voxels[x, y, z] = DIRT
                else:
                    voxels[x, y, z] = STONE
            # Fill water where terrain below water level
            for y in range(surface + 1, water_level + 1):
                if y < CHUNK_SIZE_Y:
                    voxels[x, y, z] = WATER

    # Carve caves / variation with simple threshold noise
    cave_noise = PerlinNoise(octaves=3, seed=seed + cx * 92821 + cz * 12347)
    for x in range(CHUNK_SIZE_X):
        for y in range(20, CHUNK_SIZE_Y - 10):
            for z in range(CHUNK_SIZE_Z):
                density = cave_noise([(
                    base_x + x
                ) / 32.0, (y) / 32.0, (base_z + z) / 32.0])
                if density > 0.55:
                    voxels[x, y, z] = AIR

    # Plant trees in forest biomes
    rng = random.Random(seed + cx * 1337 + cz * 7331)
    for x in range(CHUNK_SIZE_X):
        for z in range(CHUNK_SIZE_Z):
            biome = biomes[x][z]
            if biome != "forest":
                continue
            world_x = base_x + x
            world_z = base_z + z
            if noise.tree_chance(world_x, world_z) < 0.3:
                continue
            surface = heights[x, z]
            if surface + 6 >= CHUNK_SIZE_Y:
                continue
            if voxels[x, surface, z] not in (GRASS, DIRT):
                continue
            # Avoid overlapping by checking 3x3 area for leaves
            overlap = False
            for ox in range(-2, 3):
                for oz in range(-2, 3):
                    tx = x + ox
                    tz = z + oz
                    if 0 <= tx < CHUNK_SIZE_X and 0 <= tz < CHUNK_SIZE_Z:
                        if voxels[tx, surface + 4, tz] == LEAVES:
                            overlap = True
                            break
                if overlap:
                    break
            if overlap:
                continue
            # Trunk
            height = rng.randint(4, 5)
            for dy in range(1, height + 1):
                voxels[x, surface + dy, z] = WOOD
            # Leaves blob
            top = surface + height
            for ox in range(-2, 3):
                for oy in range(-2, 3):
                    for oz in range(-2, 3):
                        dist = abs(ox) + abs(oy) + abs(oz)
                        if dist <= 3:
                            tx = x + ox
                            ty = top + oy
                            tz = z + oz
                            if (
                                0 <= tx < CHUNK_SIZE_X
                                and 0 <= ty < CHUNK_SIZE_Y
                                and 0 <= tz < CHUNK_SIZE_Z
                                and voxels[tx, ty, tz] in (AIR, WATER)
                            ):
                                voxels[tx, ty, tz] = LEAVES
    voxels[:, 0, :] = BEDROCK
    return voxels


class ChunkManager:
    """Maintains loaded chunks and coordinates threading."""

    def __init__(self, seed: int, texture: Texture):
        self.seed = seed
        self.texture = texture
        self.chunks: Dict[Tuple[int, int], Chunk] = {}
        self.chunk_entities: Dict[Tuple[int, int], Entity] = {}
        self.pending: Set[Tuple[int, int]] = set()
        self.result_queue: "queue.Queue[Tuple[Tuple[int,int], VoxelArray]]" = queue.Queue()
        self.modification_cache: Dict[
            Tuple[int, int], Dict[Tuple[int, int, int], int]
        ] = {}
        self.base_chunks: Dict[Tuple[int, int], VoxelArray] = {}
        self.worker_thread = threading.Thread(target=self.worker_loop, daemon=True)
        self.generate_queue: "queue.Queue[Tuple[int, int]]" = queue.Queue()
        self.running = True
        self.worker_thread.start()

    def worker_loop(self) -> None:
        noise = WorldNoise(self.seed)
        while self.running:
            try:
                coord = self.generate_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            voxels = _generate_chunk_data(coord, self.seed, noise)
            self.result_queue.put((coord, voxels))

    def request_chunk(self, coord: Tuple[int, int]) -> None:
        if coord in self.chunks or coord in self.pending:
            return
        self.pending.add(coord)
        self.generate_queue.put(coord)

    def unload_chunk(self, coord: Tuple[int, int]) -> None:
        chunk = self.chunks.pop(coord, None)
        if chunk and chunk.entity:
            destroy(chunk.entity)
        self.chunk_entities.pop(coord, None)
        self.base_chunks.pop(coord, None)

    def update(self, player_pos: Vec3) -> None:
        cx = int(math.floor(player_pos.x / CHUNK_SIZE_X))
        cz = int(math.floor(player_pos.z / CHUNK_SIZE_Z))
        needed = set()
        for ox in range(-RENDER_RADIUS, RENDER_RADIUS + 1):
            for oz in range(-RENDER_RADIUS, RENDER_RADIUS + 1):
                coord = (cx + ox, cz + oz)
                needed.add(coord)
                if coord not in self.chunks and coord not in self.pending:
                    self.request_chunk(coord)
        # Unload far chunks
        for coord in list(self.chunks.keys()):
            if coord not in needed:
                self.unload_chunk(coord)

        # Process finished chunk generation
        while True:
            try:
                coord, voxels = self.result_queue.get_nowait()
            except queue.Empty:
                break
            self.base_chunks[coord] = voxels.copy()
            mods = self.modification_cache.get(coord, {})
            for (x, y, z), block in mods.items():
                if (
                    0 <= x < CHUNK_SIZE_X
                    and 0 <= y < CHUNK_SIZE_Y
                    and 0 <= z < CHUNK_SIZE_Z
                ):
                    voxels[x, y, z] = block
            chunk = Chunk(coord, voxels)
            self.chunks[coord] = chunk
            chunk_entity = chunk.build_mesh(self.texture)
            chunk_entity.parent = scene
            self.chunk_entities[coord] = chunk_entity
            self.pending.discard(coord)

        # Rebuild dirty chunks (e.g., after edits)
        for chunk in self.chunks.values():
            if chunk.dirty:
                if chunk.entity:
                    destroy(chunk.entity)
                chunk_entity = chunk.build_mesh(self.texture)
                chunk_entity.parent = scene
                self.chunk_entities[chunk.coord] = chunk_entity

    # Data access -------------------------------------------------------
    def world_to_chunk(self, x: int, y: int, z: int) -> Tuple[Tuple[int, int], Tuple[int, int, int]]:
        cx = math.floor(x / CHUNK_SIZE_X)
        cz = math.floor(z / CHUNK_SIZE_Z)
        lx = x - cx * CHUNK_SIZE_X
        lz = z - cz * CHUNK_SIZE_Z
        return (cx, cz), (lx, y, lz)

    def get_block(self, x: int, y: int, z: int) -> int:
        coord, local = self.world_to_chunk(x, y, z)
        chunk = self.chunks.get(coord)
        if not chunk:
            return AIR
        lx, ly, lz = local
        if not (0 <= ly < CHUNK_SIZE_Y):
            return AIR
        return chunk.get_block(lx, ly, lz)

    def set_block(self, x: int, y: int, z: int, block_id: int) -> None:
        coord, local = self.world_to_chunk(x, y, z)
        chunk = self.chunks.get(coord)
        if not chunk:
            return
        lx, ly, lz = local
        if not (0 <= ly < CHUNK_SIZE_Y):
            return
        chunk.voxels[lx, ly, lz] = block_id
        chunk.dirty = True
        base = self.base_chunks.get(coord)
        if base is None:
            base_block = _generate_chunk_data(coord, self.seed)[lx, ly, lz]
        else:
            base_block = int(base[lx, ly, lz])
        mods = self.modification_cache.setdefault(coord, {})
        key = (lx, ly, lz)
        if block_id == base_block:
            mods.pop(key, None)
        else:
            mods[key] = int(block_id)
        if not mods:
            self.modification_cache.pop(coord, None)

    # Stats --------------------------------------------------------------
    @property
    def loaded_chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def total_triangles(self) -> int:
        return sum(chunk.vertex_count // 3 for chunk in self.chunks.values())

    def shutdown(self) -> None:
        self.running = False
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)

    # Save helpers ------------------------------------------------------
    def get_modified_voxels(self) -> Dict[str, List[Tuple[int, int, int, int]]]:
        modified: Dict[str, List[Tuple[int, int, int, int]]] = {}
        for coord, edits in self.modification_cache.items():
            cx, cz = coord
            modified[f"{cx},{cz}"] = [
                (x, y, z, block) for (x, y, z), block in edits.items()
            ]
        return modified

    def apply_modifications(self, modifications: Dict[str, List[List[int]]]) -> None:
        for key, edits in modifications.items():
            cx, cz = map(int, key.split(","))
            chunk = self.chunks.get((cx, cz))
            mods = self.modification_cache.setdefault((cx, cz), {})
            for x, y, z, block in edits:
                mods[(int(x), int(y), int(z))] = int(block)
            if chunk:
                for (x, y, z), block in mods.items():
                    if (
                        0 <= x < CHUNK_SIZE_X
                        and 0 <= y < CHUNK_SIZE_Y
                        and 0 <= z < CHUNK_SIZE_Z
                    ):
                        chunk.voxels[x, y, z] = block
                chunk.dirty = True


# ---------------------------------------------------------------------------
# Ray casting utility
# ---------------------------------------------------------------------------


def grid_raycast(origin: Vec3, direction: Vec3, max_distance: float) -> Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """Perform a DDA voxel raycast.

    Returns (block_pos, normal) if hit, otherwise None.
    """
    direction = direction.normalized()
    step = Vec3(sign(direction.x), sign(direction.y), sign(direction.z))
    t_max = Vec3(
        calc_t_max(origin.x, direction.x),
        calc_t_max(origin.y, direction.y),
        calc_t_max(origin.z, direction.z),
    )
    t_delta = Vec3(
        abs(1 / direction.x) if direction.x != 0 else math.inf,
        abs(1 / direction.y) if direction.y != 0 else math.inf,
        abs(1 / direction.z) if direction.z != 0 else math.inf,
    )
    block = Vec3(math.floor(origin.x), math.floor(origin.y), math.floor(origin.z))
    face = (0, 0, 0)
    distance = 0.0
    while distance <= max_distance:
        yield_block = (int(block.x), int(block.y), int(block.z))
        if distance >= 0:
            yield_normal = (-face[0], -face[1], -face[2])
            yield yield_block, yield_normal
        if t_max.x < t_max.y and t_max.x < t_max.z:
            block.x += step.x
            distance = t_max.x
            t_max.x += t_delta.x
            face = (int(step.x), 0, 0)
        elif t_max.y < t_max.z:
            block.y += step.y
            distance = t_max.y
            t_max.y += t_delta.y
            face = (0, int(step.y), 0)
        else:
            block.z += step.z
            distance = t_max.z
            t_max.z += t_delta.z
            face = (0, 0, int(step.z))
    return None


def calc_t_max(origin: float, direction: float) -> float:
    if direction > 0:
        return ((math.floor(origin) + 1) - origin) / direction
    elif direction < 0:
        return (origin - math.floor(origin)) / -direction
    else:
        return math.inf


def sign(value: float) -> int:
    return -1 if value < 0 else 1


# ---------------------------------------------------------------------------
# Player controller
# ---------------------------------------------------------------------------


class Player(Entity):
    def __init__(self, chunk_manager: ChunkManager):
        super().__init__()
        self.chunk_manager = chunk_manager
        self.velocity = Vec3(0, 0, 0)
        self.speed = WALK_SPEED
        self.gravity = GRAVITY
        self.camera_pivot = Entity(parent=self, position=Vec3(0, PLAYER_HEIGHT * 0.85, 0))
        camera.parent = self.camera_pivot
        camera.position = Vec3(0, 0, 0)
        camera.rotation = Vec3(0, 0, 0)
        mouse.locked = True
        window.cursor.visible = False
        self.selected_block = HOTBAR_BLOCKS[0]
        self._rotation_y = 0
        self._rotation_x = 0

    def update(self):
        dt = time.dt
        self.speed = SPRINT_SPEED if held_keys.get("shift") else WALK_SPEED
        direction = Vec3(0, 0, 0)
        forward = Vec3(math.sin(math.radians(self.rotation_y)), 0, math.cos(math.radians(self.rotation_y)))
        right = Vec3(forward.z, 0, -forward.x)
        if held_keys.get("w"):
            direction += forward
        if held_keys.get("s"):
            direction -= forward
        if held_keys.get("d"):
            direction += right
        if held_keys.get("a"):
            direction -= right
        if direction.length() > 0:
            direction = direction.normalized()
        self.velocity.x = direction.x * self.speed
        self.velocity.z = direction.z * self.speed
        self.velocity.y -= self.gravity * dt

        # Move stepwise for collision
        self.position += self.move_axis(Vec3(self.velocity.x * dt, 0, 0), axis="x")
        self.position += self.move_axis(Vec3(0, self.velocity.y * dt, 0), axis="y")
        self.position += self.move_axis(Vec3(0, 0, self.velocity.z * dt), axis="z")

        # Jump
        if held_keys.get("space") and self.is_grounded():
            self.velocity.y = JUMP_VELOCITY

        # Mouse look
        if mouse.locked:
            self._rotation_y += mouse.velocity[0] * 100
            self._rotation_x = max(-85, min(85, self._rotation_x + mouse.velocity[1] * 100))
            self.rotation_y = self._rotation_y
            self.camera_pivot.rotation_x = self._rotation_x

    # ------------------------------------------------------------------
    def is_grounded(self) -> bool:
        base = self.position + Vec3(0, 0.1, 0)
        for dx in (-PLAYER_RADIUS, PLAYER_RADIUS):
            for dz in (-PLAYER_RADIUS, PLAYER_RADIUS):
                check = base + Vec3(dx, -PLAYER_HEIGHT * 0.5, dz)
                if self.chunk_manager.get_block(math.floor(check.x), math.floor(check.y), math.floor(check.z)) != AIR:
                    return True
        return False

    def move_axis(self, delta: Vec3, axis: str) -> Vec3:
        if delta.length() == 0:
            return Vec3(0, 0, 0)
        offset = Vec3(0, 0, 0)
        setattr(offset, axis, getattr(delta, axis))
        new_pos = self.position + offset
        min_x = new_pos.x - PLAYER_RADIUS
        max_x = new_pos.x + PLAYER_RADIUS
        min_y = new_pos.y
        max_y = new_pos.y + PLAYER_HEIGHT
        min_z = new_pos.z - PLAYER_RADIUS
        max_z = new_pos.z + PLAYER_RADIUS
        for x in (math.floor(min_x), math.floor(max_x)):
            for y in range(math.floor(min_y), math.floor(max_y) + 1):
                for z in (math.floor(min_z), math.floor(max_z)):
                    if self.chunk_manager.get_block(x, y, z) != AIR:
                        setattr(offset, axis, 0)
                        if axis == "y" and delta.y < 0:
                            self.velocity.y = 0
                        return offset
        return offset


# ---------------------------------------------------------------------------
# UI overlay
# ---------------------------------------------------------------------------


class HUD:
    def __init__(self, player: Player, chunk_manager: ChunkManager):
        self.player = player
        self.chunk_manager = chunk_manager
        self.crosshair = Text(
            text="+",
            origin=(0, 0),
            color=color.white,
            position=(0, 0, -0.5),
            scale=2
        )
        self.hotbar_slots: List[Text] = []
        for idx, block in enumerate(HOTBAR_BLOCKS, start=1):
            slot = Text(
                text=f"{idx}:{BLOCK_NAMES.get(block, 'Unknown')}",
                origin=(-.5, -.5),
                position=(-0.8, -0.45 + (idx - 1) * 0.04),
                scale=1,
            )
            self.hotbar_slots.append(slot)
        self.fps_text = Text(text="", origin=(-.5, .5), position=(-0.88, 0.47), scale=0.8)
        self.chunk_text = Text(text="", origin=(-.5, .5), position=(-0.88, 0.42), scale=0.7)
        self.save_button = Button(text="Save", position=(0.75, -0.45), color=color.azure, scale=0.08)
        self.save_button.on_click = self.manual_save

    def manual_save(self):
        save_world(self.player, self.chunk_manager)

    def update(self):
        self.fps_text.text = f"FPS: {int(1 / max(1e-6, time.dt))}"
        self.chunk_text.text = (
            f"Chunks: {self.chunk_manager.loaded_chunk_count}\n"
            f"Tris: {self.chunk_manager.total_triangles}"
        )
        for idx, block in enumerate(HOTBAR_BLOCKS, start=1):
            slot = self.hotbar_slots[idx - 1]
            if self.player.selected_block == block:
                slot.color = color.azure
            else:
                slot.color = color.white


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------


def save_world(player: Player, chunk_manager: ChunkManager) -> None:
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    data = {
        "seed": chunk_manager.seed,
        "player": {
            "position": [player.position.x, player.position.y, player.position.z],
            "rotation": [player.rotation_y, player.camera_pivot.rotation_x],
        },
        "modified": chunk_manager.get_modified_voxels(),
    }
    SAVE_FILE.write_text(json.dumps(data))


def load_world(chunk_manager: ChunkManager, player: Player) -> None:
    if not SAVE_FILE.exists():
        return
    data = json.loads(SAVE_FILE.read_text())
    pos = data.get("player", {}).get("position", [0, 70, 0])
    rot = data.get("player", {}).get("rotation", [0, 0])
    player.position = Vec3(*pos)
    player.rotation_y = rot[0]
    player.camera_pivot.rotation_x = rot[1]
    chunk_manager.apply_modifications(data.get("modified", {}))


# ---------------------------------------------------------------------------
# Game bootstrap
# ---------------------------------------------------------------------------


def handle_input(key):
    global player, chunk_manager, hud
    if key == "escape":
        mouse.locked = False
        window.cursor.visible = True
    if key == "left mouse down":
        if not mouse.locked:
            mouse.locked = True
            window.cursor.visible = False
        handle_block_interaction(break_block=True)
    elif key == "right mouse down":
        handle_block_interaction(break_block=False)
    elif key == "wheel up" or key == "wheel down":
        index = HOTBAR_BLOCKS.index(player.selected_block)
        if key == "wheel up":
            index = (index + 1) % len(HOTBAR_BLOCKS)
        else:
            index = (index - 1) % len(HOTBAR_BLOCKS)
        player.selected_block = HOTBAR_BLOCKS[index]
    elif key in [str(i) for i in range(1, len(HOTBAR_BLOCKS) + 1)]:
        player.selected_block = HOTBAR_BLOCKS[int(key) - 1]
    elif key == "p":
        save_screenshot()


def handle_block_interaction(break_block: bool) -> None:
    origin = player.camera_pivot.world_position
    direction = player.camera_pivot.forward
    for block_pos, normal in grid_raycast(origin, direction, MAX_RAYCAST_DISTANCE):
        bx, by, bz = block_pos
        block_id = chunk_manager.get_block(bx, by, bz)
        if block_id == AIR:
            continue
        if break_block:
            if block_id != BEDROCK:
                chunk_manager.set_block(bx, by, bz, AIR)
            return
        else:
            px, py, pz = bx + normal[0], by + normal[1], bz + normal[2]
            if not (0 <= py < CHUNK_SIZE_Y):
                return
            # Avoid placing inside the player's collider
            player_min = Vec3(
                player.position.x - PLAYER_RADIUS,
                player.position.y,
                player.position.z - PLAYER_RADIUS,
            )
            player_max = Vec3(
                player.position.x + PLAYER_RADIUS,
                player.position.y + PLAYER_HEIGHT,
                player.position.z + PLAYER_RADIUS,
            )
            block_min = Vec3(px, py, pz)
            block_max = block_min + Vec3(1, 1, 1)
            if (
                block_max.x > player_min.x
                and block_min.x < player_max.x
                and block_max.y > player_min.y
                and block_min.y < player_max.y
                and block_max.z > player_min.z
                and block_min.z < player_max.z
            ):
                return
            chunk_manager.set_block(px, py, pz, player.selected_block)
            return


# ---------------------------------------------------------------------------
# Misc utilities
# ---------------------------------------------------------------------------


def update():
    chunk_manager.update(player.position)
    hud.update()


def save_screenshot():
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    path = DATA_FOLDER / f"screenshot_{int(pytime.time())}.png"
    window.screen_texture.save(str(path))


def on_exit():
    save_world(player, chunk_manager)
    chunk_manager.shutdown()


# Global references used by Ursina callbacks
player: Player
chunk_manager: ChunkManager
hud: HUD


if __name__ == "__main__":
    from ursina import Ursina, held_keys

    ensure_atlas()
    app = Ursina(development_mode=False)
    window.color = color.rgb(120, 200, 255)
    window.exit_button.enabled = False

    seed = random.randint(0, 1_000_000)
    if SAVE_FILE.exists():
        try:
            saved_seed = json.loads(SAVE_FILE.read_text()).get("seed")
            if isinstance(saved_seed, int):
                seed = saved_seed
        except Exception:
            pass
    texture = ensure_atlas()
    chunk_manager = ChunkManager(seed, texture)
    player = Player(chunk_manager)
    player.position = Vec3(0, 70, 0)
    hud = HUD(player, chunk_manager)

    load_world(chunk_manager, player)

    def input(key):
        handle_input(key)

    application.run_in_background = True
    application.exit_func = on_exit
    app.run()

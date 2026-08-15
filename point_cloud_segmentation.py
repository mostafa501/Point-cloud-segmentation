"""Point cloud segmentation helpers."""

from __future__ import annotations

from math import dist
from typing import Iterable, Sequence


Point3D = Sequence[float]


def segment_point_cloud(
    points: Iterable[Point3D], eps: float = 0.5, min_points: int = 5
) -> list[int]:
    """Segment points into clusters using a DBSCAN-style approach.

    Returns one label per input point. Noise points are labelled ``-1``.
    Cluster labels are zero-based.
    """
    if eps <= 0:
        raise ValueError("eps must be greater than 0")
    if min_points < 1:
        raise ValueError("min_points must be at least 1")

    cloud = [tuple(float(value) for value in point) for point in points]
    for point in cloud:
        if len(point) != 3:
            raise ValueError("each point must have exactly 3 values")

    labels = [-1] * len(cloud)
    visited = [False] * len(cloud)
    cluster_id = 0

    def region_query(index: int) -> list[int]:
        center = cloud[index]
        return [
            neighbor
            for neighbor, point in enumerate(cloud)
            if dist(center, point) <= eps
        ]

    for index in range(len(cloud)):
        if visited[index]:
            continue

        visited[index] = True
        neighbors = region_query(index)
        if len(neighbors) < min_points:
            labels[index] = -1
            continue

        labels[index] = cluster_id
        seeds = [neighbor for neighbor in neighbors if neighbor != index]
        seed_pos = 0

        while seed_pos < len(seeds):
            current = seeds[seed_pos]
            seed_pos += 1

            if not visited[current]:
                visited[current] = True
                current_neighbors = region_query(current)
                if len(current_neighbors) >= min_points:
                    for neighbor in current_neighbors:
                        if neighbor not in seeds:
                            seeds.append(neighbor)

            if labels[current] == -1:
                labels[current] = cluster_id

        cluster_id += 1

    return labels

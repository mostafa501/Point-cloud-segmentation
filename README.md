# Point-cloud-segmentation

Simple point cloud segmentation utilities.

## Usage

```python
from point_cloud_segmentation import segment_point_cloud

points = [
    (0.0, 0.0, 0.0),
    (0.1, 0.0, 0.0),
    (5.0, 5.0, 5.0),
]

labels = segment_point_cloud(points, eps=0.25, min_points=2)
# Example output: [0, 0, -1]
```
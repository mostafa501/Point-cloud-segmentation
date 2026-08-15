import open3d as o3d
import numpy as np

# ------------------------------------------------------------
# 1. Load point cloud
# ------------------------------------------------------------
pcd = o3d.io.read_point_cloud("input.pcd")

# ------------------------------------------------------------
# 2. Remove noise
# ------------------------------------------------------------
pcd, _ = pcd.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=2.0
)

# ------------------------------------------------------------
# 3. Downsample
# ------------------------------------------------------------
pcd = pcd.voxel_down_sample(voxel_size=0.05)

# ------------------------------------------------------------
# 4. DBSCAN segmentation
# ------------------------------------------------------------
labels = np.array(
    pcd.cluster_dbscan(
        eps=0.10,
        min_points=20,
        print_progress=True
    )
)

# ------------------------------------------------------------
# 5. Extract clusters
# ------------------------------------------------------------
num_clusters = labels.max() + 1

print(f"Number of clusters: {num_clusters}")

for i in range(num_clusters):

    indices = np.where(labels == i)[0]

    cluster = pcd.select_by_index(indices)

    # Save each segment
    o3d.io.write_point_cloud(
        f"segment_{i + 1}.ply",
        cluster
    )

# ------------------------------------------------------------
# 6. Visualize segmentation
# ------------------------------------------------------------
max_label = labels.max()

colors = np.zeros((len(labels), 3))

if max_label >= 0:
    colors = plt_colors = np.random.rand(max_label + 1, 3)

    for i in range(len(labels)):
        if labels[i] >= 0:
            colors[i] = plt_colors[labels[i]]
        else:
            colors[i] = [0, 0, 0]

pcd.colors = o3d.utility.Vector3dVector(colors)

o3d.visualization.draw_geometries([pcd])
import unittest

from point_cloud_segmentation import segment_point_cloud


class SegmentPointCloudTests(unittest.TestCase):
    def test_segments_two_clusters(self) -> None:
        points = [
            (0.0, 0.0, 0.0),
            (0.1, 0.0, 0.0),
            (0.0, 0.1, 0.0),
            (5.0, 5.0, 5.0),
            (5.1, 5.0, 5.0),
            (5.0, 5.1, 5.0),
        ]

        labels = segment_point_cloud(points, eps=0.25, min_points=2)

        self.assertEqual(labels[:3], [0, 0, 0])
        self.assertEqual(labels[3:], [1, 1, 1])

    def test_marks_sparse_point_as_noise(self) -> None:
        points = [
            (0.0, 0.0, 0.0),
            (0.1, 0.0, 0.0),
            (2.0, 2.0, 2.0),
        ]

        labels = segment_point_cloud(points, eps=0.2, min_points=2)

        self.assertEqual(labels, [0, 0, -1])

    def test_validates_parameters(self) -> None:
        with self.assertRaises(ValueError):
            segment_point_cloud([(0, 0, 0)], eps=0)

        with self.assertRaises(ValueError):
            segment_point_cloud([(0, 0, 0)], min_points=0)

        with self.assertRaises(ValueError):
            segment_point_cloud([(0, 0)], eps=1.0, min_points=1)


if __name__ == "__main__":
    unittest.main()

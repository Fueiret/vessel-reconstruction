"""Snake3D inherits the constraints from the existing Centerline3D domain type."""
import numpy as np
import pytest
from vessel_reconstruction.methods.snake_method.snake_3d import Snake3D


def test_valid_snake_is_readonly_and_independent():
    points=np.array([[0.,0.,3.],[1.,0.,3.],[2.,0.,3.]])
    snake=Snake3D(points=points)
    points[1,0]=777
    assert snake.points[1,0]==1
    with pytest.raises(ValueError):
        snake.points[1,0]=0


@pytest.mark.parametrize("invalid", [np.zeros((2,2)),np.zeros((0,3)),np.zeros((1,3)),
                                    np.zeros((2,3)),np.array([[0.,0.,1.],[np.nan,1.,1.]])])
def test_invalid_snake_points_rejected(invalid):
    with pytest.raises(ValueError):
        Snake3D(points=invalid)

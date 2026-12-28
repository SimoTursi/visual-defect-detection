import numpy as np

from src.figures import close_up_box


def test_close_up_contains_the_defect_and_stays_inside():
    for row, column in ((0, 0), (99, 99), (50, 20)):
        mask = np.zeros((100, 100), dtype=bool)
        mask[row, column] = True
        top, left, side = close_up_box(mask)
        assert 0 <= top and top + side <= 100
        assert 0 <= left and left + side <= 100
        assert top <= row < top + side
        assert left <= column < left + side


def test_close_up_of_a_huge_defect_is_the_whole_image():
    assert close_up_box(np.ones((100, 100), dtype=bool)) == (0, 0, 100)

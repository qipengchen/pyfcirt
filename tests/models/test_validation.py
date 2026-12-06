from pyfcirt.common.validation import fixed_values_match


def test_fixed_values_match_accepts_lists_with_sample_axes_and_positions():
    values = [[[1.0, 9.0], [8.0, 4.0]], [[1.0, 7.0], [6.0, 4.0]]]
    template = [[1.0, 0.0], [0.0, 4.0]]

    assert fixed_values_match(values, template, positions=[0, 3])
    assert not fixed_values_match(values, template, positions=[1, 3])

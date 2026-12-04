import pytest
from symrs import E, dsp


def test_z_transform_filter_stability_and_tustin_roundtrip():
    transformed = dsp.z_transform(dsp.CausalSequence.geometric("1/2"))
    assert transformed.roc_radius == E("1/2")
    restored = dsp.inverse_z_transform(transformed.expression)
    assert restored.roc_radius == E("1/2")
    assert [restored.sample(i) for i in range(4)] == [E(1), E("1/2"), E("1/4"), E("1/8")]

    filt = dsp.DigitalFilter([1], [1, "-1/2"])
    assert filt.poles() == [(E("1/2"), 1)]
    assert filt.zeros() == [(E(0), 1)]
    assert filt.is_strictly_stable()
    assert all(value.eval_f64({}) > 0 for value in filt.jury_margins())
    assert filt.frequency_response(0).eval_f64({}) == pytest.approx(2)
    assert filt.impulse_response(3) == [E(1), E("1/2"), E("1/4")]
    assert not dsp.DigitalFilter([1], [1, -2]).is_strictly_stable()

    analog = E("1/(s+a)")
    discretized = dsp.DigitalFilter.from_analog(analog, "s", "z", 1)
    assert discretized.to_analog("s", 1) == analog

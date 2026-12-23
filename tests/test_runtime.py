import pytest

from weightlab.runtime import observe, save_captures


def test_hook(tmp_path):
    torch = pytest.importorskip("torch")
    module = torch.nn.Identity().eval()
    x = torch.ones(1, 3, 2)
    with torch.inference_mode():
        with observe(module) as good:
            module(2 * x)
        with observe(module, feature=0, donor=good[0]) as before:
            assert module(x).tolist() == [[[1, 1], [1, 1], [2, 1]]]
            assert before[0].tolist() == [[1, 1]]
        with pytest.raises(ValueError), observe(module, factor=0, max_calls=1):
            assert module(x)[0, -1, 0] == 0
            module(x)
        assert torch.equal(module(x), torch.ones_like(x))
    from safetensors.numpy import load_file

    save_captures(tmp_path / "run", good=good, before=before)
    assert load_file(str(tmp_path / "run" / "captures.safetensors"))[
        "good"
    ].tolist() == [[2, 2]]

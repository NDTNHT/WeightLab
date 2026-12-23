import os
from shutil import copyfile

import numpy as np
from safetensors.numpy import save_file

from weightlab.checkpoint import Checkpoint


def test_copy_accepted_but_changed_payload_rejected(tmp_path):
    original = tmp_path / "original"
    replica = tmp_path / "copy"
    original.mkdir()
    replica.mkdir()
    name = "test.safetensors"
    save_file({"tensor": np.ones((2, 3), dtype="f")}, str(original / name))
    source = Checkpoint(original)
    digest = source.content_digest()["content_sha256"]
    path = replica / name
    copyfile(original / name, path)
    os.utime(path, (1000000000, 1000000000))
    copied = Checkpoint(replica)
    assert copied.identity != source.identity
    assert copied.layout_identity == source.layout_identity
    assert copied.content_digest()["content_sha256"] == digest

    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\x00")
    modified = Checkpoint(replica)
    assert modified.layout_identity == source.layout_identity
    assert modified.content_digest()["content_sha256"] != digest

    (replica / "config.json").write_text("{}")
    assert Checkpoint(replica).layout_identity != source.layout_identity

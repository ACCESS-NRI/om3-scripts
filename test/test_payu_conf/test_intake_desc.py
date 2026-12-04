from os import chdir

import sys
from pathlib import Path

path_root = Path(__file__).parents[2]
sys.path.append(str(path_root))

from payu_config.postscript.build_intake_ds import description, payu_catalog_enabled


def test_no_metadata_file(tmp_path):
    chdir(tmp_path)
    desc = description()
    assert desc.startswith("intake-esm datastore for experiment in folder")


def test_empty_metadata_file(tmp_path):
    chdir(tmp_path)
    open("metadata,yaml", "a").close()
    desc = description()
    assert desc.startswith("intake-esm datastore for experiment in folder")


def test_metadata_file(tmp_path):
    chdir(tmp_path)
    f = open(f"{tmp_path}/metadata.yaml", "w")
    print("experiment_uuid: ccedea3c-b42a-4d98-82a1-6a3255549fc6", file=f)
    f.close()
    desc = description()
    assert desc.startswith("intake-esm datastore for experiment ccedea3c")


def _write_config(tmp_path, text):
    with open(tmp_path / "config.yaml", "w") as f:
        f.write(text)


def test_catalog_no_config_file(tmp_path):
    chdir(tmp_path)
    assert not payu_catalog_enabled()


def test_catalog_not_in_config(tmp_path):
    chdir(tmp_path)
    _write_config(tmp_path, "model: access-om3\n")
    assert not payu_catalog_enabled()


def test_catalog_disabled(tmp_path):
    chdir(tmp_path)
    _write_config(tmp_path, "catalog:\n    enable: false\n")
    assert not payu_catalog_enabled()


def test_catalog_enabled(tmp_path):
    chdir(tmp_path)
    _write_config(tmp_path, "catalog:\n    enable: true\n    walltime: 0:30:00\n")
    assert payu_catalog_enabled()


def test_empty_config_file(tmp_path):
    chdir(tmp_path)
    _write_config(tmp_path, "")
    assert not payu_catalog_enabled()

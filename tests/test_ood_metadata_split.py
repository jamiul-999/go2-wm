import json

import h5py
import pytest

from go2_wm.splits import infer_ood_episode_ids, make_split, validate_manifest


def test_ood_split_inferred_from_collection_metadata(tmp_path):
    shard=tmp_path/"profiles.h5"
    with h5py.File(shard,"w") as h5:
        root=h5.create_group("episodes")
        for episode_id,profile,role in (
            ("id0","train_randomized","id"),("ood0","ood_low_friction","ood")):
            group=root.create_group(episode_id)
            group.attrs["metadata_json"]=json.dumps({
                "collection_spec":{"profile":profile,"metadata":{"split_role":role}}})
    assert infer_ood_episode_ids(shard)==["ood0"]


def test_split_validation_rejects_duplicates_unknowns_and_ood_leakage():
    manifest=make_split(["a","b","c","ood"],seed=3,ood_episode_ids=["ood"])
    assert validate_manifest(manifest,episode_ids=["a","b","c","ood"],
                             episode_profiles={"ood":"ood_low_friction"})
    duplicate={"splits":{"train":["a","a"],"validation":["b"],"test_id":["c"]}}
    with pytest.raises(ValueError,match="duplicate"):
        validate_manifest(duplicate)
    unknown={"splits":{"train":["a"],"validation":["b"],"test_id":["z"]}}
    with pytest.raises(ValueError,match="unknown"):
        validate_manifest(unknown,episode_ids=["a","b","c"])
    misplaced={"splits":{"train":["ood"],"validation":["b"],"test_id":["c"]}}
    with pytest.raises(ValueError,match="OOD profile"):
        validate_manifest(misplaced,episode_profiles={"ood":"ood_low_friction"})

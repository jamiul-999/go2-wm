import json
import h5py
from go2_wm.splits import infer_ood_episode_ids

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

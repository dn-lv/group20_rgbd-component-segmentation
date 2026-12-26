"""Recompute the historical train-only depth statistics; never use val/test."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('outputs/recomputed_depth_stats.json'))
    args=parser.parse_args()
    data=json.loads((args.data_root/'annotations/train.json').read_text())
    if len(data['images'])<128:raise ValueError('Full training metadata required; do not use demonstration val examples')
    indices=np.linspace(0,len(data['images'])-1,128,dtype=int)
    values=[];invalid=total=0
    for index in indices:
        im=data['images'][int(index)]
        with Image.open(args.data_root/im['depth_file_name']) as source:raw=np.asarray(source)
        valid=raw!=im['depth_invalid_code'];invalid+=int((~valid).sum());total+=raw.size
        meters=raw[valid].astype(np.float32)*im['depth_scale_m']
        values.append(meters[::max(1,len(meters)//8192)])
    values=np.concatenate(values);low,high=np.percentile(values,[1,99]);clipped=np.clip(values,low,high)
    std=float(clipped.std());assert std>1e-6
    result=dict(clip_m=[float(low),float(high)],mean_m=float(clipped.mean()),std_m=std,
       sampled_training_images=128,sampled_valid_pixels=len(values),invalid_fraction=invalid/total,
       training_image_ids=[data['images'][int(i)]['id'] for i in indices],
       method='Train-only sampled valid depths; clip p1/p99, standardize; invalid normalized to 0')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""Read-only validation of portable package, examples, weights and optional SHA256 manifest."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/matplotlib'))


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()


def eligible(path):
    relative=path.relative_to(ROOT)
    return path.is_file() and not path.is_symlink() and not any(x in relative.parts for x in ['__pycache__','outputs','.git','.matplotlib']) and not str(relative).startswith('results/verification/') and path.name!='MANIFEST.json' and path.suffix not in ['.pyc','.lock']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-configs',action='store_true')
    parser.add_argument('--write-manifest',action='store_true',help='Refresh content hashes after an intentional package change')
    parser.add_argument('--skip-hashes',action='store_true')
    parser.add_argument('--load-models',action='store_true',help='Build both models on CPU and strictly load their selected weights')
    args=parser.parse_args()
    result=dict(checks='running',root=str(ROOT),data={},models={},configs={})
    import numpy as np
    from PIL import Image
    from pycocotools import mask as mu
    examples=ROOT/'examples'
    val=json.loads((examples/'annotations/val.json').read_text())
    test=json.loads((examples/'test_images.json').read_text())
    ids=set();annotations={}
    for image in val['images']:
        assert image['id'] not in ids;ids.add(image['id'])
    for annotation in val['annotations']:
        assert annotation['image_id'] in ids and annotation['category_id']==1
        mask=mu.decode(annotation['segmentation'])
        assert mask.shape==(1024,1024) and mask.any()
        annotations[annotation['image_id']]=annotations.get(annotation['image_id'],0)+1
    for image in val['images']+test['images']:
        assert image['depth_scale_m']>0
        with Image.open(examples/image['file_name']) as source:assert source.size==(1024,1024)
        with Image.open(examples/image['depth_file_name']) as source:
            depth=np.asarray(source);assert depth.shape==(1024,1024) and depth.dtype.kind=='u'
        assert image['height']==image['width']==1024
    assert not (examples/'annotations/train.json').exists(), 'Examples must not masquerade as training data'
    result['data']=dict(val_images=len(ids),val_instances=len(val['annotations']),test_images=len(test['images']),all_shapes=[1024,1024],checks='passed')
    import torch
    torch.set_num_threads(2)
    for kind in ['baseline','improved']:
        for suffix in ['rgbd','init']:
            path=ROOT/f'weights/{kind}_{suffix}.pth';checkpoint=torch.load(path,map_location='cpu');state=checkpoint['state_dict']
            assert all(torch.isfinite(value).all() for value in state.values() if value.is_floating_point())
            assert state['backbone.conv1.weight'].shape[1]==(4 if kind=='baseline' else 3)
            assert state['panoptic_head.query_feat.weight'].shape[0]==(100 if kind=='baseline' else 200)
            if kind=='improved':
                assert state['backbone.depth_stem.0.0.weight'].shape[1]==5
                assert state['backbone.fusion_scales'].shape==(4,)
            result['models'][path.name]=dict(bytes=path.stat().st_size,checks='passed')
            del checkpoint,state;gc.collect()
    if args.check_configs:
        from mmdet.utils import register_all_modules
        from mmengine.config import Config
        register_all_modules(init_default_scope=True)
        for name in ['baseline_rgbd','improved_train','improved_rgbd']:
            kind='baseline' if name.startswith('baseline') else 'improved'
            path=ROOT/f'configs/{name}.py';text=path.read_text()
            assert '/data/lvdn/' not in text and '/home/lvdn/' not in text and '_base_ =' not in text
            cfg=Config.fromfile(str(path))
            assert cfg.train_dataloader.dataset.ann_file=='annotations/train.json'
            assert cfg.val_dataloader.dataset.ann_file=='annotations/val.json'
            assert cfg.train_cfg.max_epochs==6 and cfg.train_cfg.val_interval==(2 if kind=='baseline' else 1)
            assert cfg.model.test_cfg.max_per_image==100
            assert cfg.model.panoptic_head.num_queries==(100 if kind=='baseline' else 200)
            if kind=='improved':
                assert cfg.model.panoptic_head.type=='SmallMaskPointHead'
                assert cfg.model.panoptic_fusion_head.type=='QualityRankMaskFormerFusionHead'
                assert cfg.custom_hooks==[]
                assert cfg.model.panoptic_head.small_area==1024
                assert cfg.load_from=='weights/improved_init.pth'
            target=1792 if name=='improved_rgbd' else 1024
            for pipeline in [cfg.test_pipeline,cfg.val_dataloader.dataset.pipeline,cfg.test_dataloader.dataset.pipeline]:
                assert [tuple(step['scale']) for step in pipeline if step['type']=='Resize']==[(target,target)]
            result['configs'][name]=dict(checks='passed',train='annotations/train.json',validation='annotations/val.json',epochs=6,validation_interval=cfg.train_cfg.val_interval)
    if args.load_models:
        from tools.runtime import build_config,configure_device
        configure_device(device='cpu')
        from mmdet.registry import MODELS
        from mmdet.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        result['strict_loads']={}
        for kind in ['baseline','improved']:
            cfg=build_config(kind)
            model=MODELS.build(cfg.model)
            state=torch.load(cfg.load_from,map_location='cpu')['state_dict']
            model.load_state_dict(state,strict=True)
            result['strict_loads'][kind]=dict(checks='passed',parameters=sum(p.numel() for p in model.parameters()))
            del model,state;gc.collect()
    manifest=ROOT/'MANIFEST.json'
    if args.write_manifest:
        contents={str(path.relative_to(ROOT)):dict(bytes=path.stat().st_size,sha256=digest(path)) for path in sorted(ROOT.rglob('*')) if eligible(path)}
        manifest.write_text(json.dumps(dict(algorithm='sha256',files=contents),ensure_ascii=False,indent=2)+'\n')
        result['manifest_written']=len(contents)
    if manifest.exists() and not args.skip_hashes:
        contents=json.loads(manifest.read_text())['files']
        for name,expected in contents.items():
            path=ROOT/name
            assert path.is_file() and path.stat().st_size==expected['bytes'],f'Missing or changed file: {name}'
            assert digest(path)==expected['sha256'],f'Hash mismatch: {name}'
        result['hashes_verified']=len(contents)
    result['checks']='passed'
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

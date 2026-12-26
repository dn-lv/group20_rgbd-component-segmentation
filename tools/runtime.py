"""Portable RGB-D runtime. Importing this module does not import torch or use CUDA."""
from __future__ import annotations

import contextlib
import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import sys
import time


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_DEVICE_STATE = None


def model_paths(kind, training=False):
    if kind not in ('baseline', 'improved'):
        raise ValueError('model must be baseline or improved')
    config_name = 'improved_train.py' if training and kind == 'improved' else f'{kind}_rgbd.py'
    return dict(config=PACKAGE_ROOT / 'configs' / config_name,
                checkpoint=PACKAGE_ROOT / 'weights' / f'{kind}_rgbd.pth',
                init_checkpoint=PACKAGE_ROOT / 'weights' / f'{kind}_init.pth')


def prepare_cuda_environment(root=None, environment=None):
    """Use an existing installed driver through a package-local compatibility link."""
    root = Path(root or PACKAGE_ROOT).resolve()
    environment = os.environ if environment is None else environment
    try:
        ctypes.CDLL('libcuda.so')
        return dict(libcuda='unversioned installed driver already loadable')
    except OSError as error:
        lookup_error = str(error)
    for candidate in (Path('/usr/lib/x86_64-linux-gnu/libcuda.so.1'),
                      Path('/lib/x86_64-linux-gnu/libcuda.so.1'),
                      Path('/usr/lib64/libcuda.so.1')):
        if not candidate.is_file():
            continue
        target = candidate.resolve()
        # Never link toolkit stubs and never modify installed driver files.
        ctypes.CDLL(str(target))
        directory = root / 'outputs' / 'cuda_compat'
        directory.mkdir(parents=True, exist_ok=True)
        alias = directory / 'libcuda.so'
        if alias.is_symlink():
            if alias.resolve() != target:
                raise RuntimeError(f'Existing CUDA alias points elsewhere: {alias}')
        elif alias.exists():
            raise RuntimeError(f'Refusing to overwrite {alias}')
        else:
            alias.symlink_to(target)
        old = environment.get('LD_LIBRARY_PATH', '')
        entries = [value for value in old.split(os.pathsep) if value]
        if str(directory) not in entries:
            environment['LD_LIBRARY_PATH'] = os.pathsep.join([str(directory)] + entries)
        return dict(libcuda=str(alias), target=str(target),
                    unversioned_lookup_error=lookup_error,
                    LD_LIBRARY_PATH=environment.get('LD_LIBRARY_PATH', ''))
    raise RuntimeError('Installed libcuda.so.1 was not found; use --device cpu or an existing CUDA driver')


def bootstrap_cuda_environment(device='cuda'):
    """CLI bootstrap before importing torch; restart once if loader search paths change."""
    if device == 'cpu':
        return dict(device='cpu')
    if device != 'cuda':
        raise ValueError('device must be cpu or cuda')
    previous = os.environ.get('LD_LIBRARY_PATH', '')
    info = prepare_cuda_environment()
    if previous != os.environ.get('LD_LIBRARY_PATH', ''):
        if os.environ.get('RGBD_PACKAGE_CUDA_BOOTSTRAPPED') == '1':
            raise RuntimeError('The local CUDA driver alias remains unavailable after bootstrap')
        os.environ['RGBD_PACKAGE_CUDA_BOOTSTRAPPED'] = '1'
        os.execve(sys.executable, [sys.executable] + sys.argv, os.environ.copy())
    return info


def configure_device(gpu=0, device='cuda', threads=2):
    """Select one explicit physical GPU or CPU; never set an allocator memory cap."""
    global _DEVICE_STATE
    if device not in ('cpu', 'cuda') or not isinstance(threads, int) or threads < 1:
        raise ValueError('Expected cpu/cuda device and positive integer threads')
    gpu = int(gpu)
    if gpu < 0:
        raise ValueError('gpu must be a nonnegative physical index')
    requested = (device, gpu if device == 'cuda' else None, threads)
    if _DEVICE_STATE is not None:
        if _DEVICE_STATE != requested:
            raise RuntimeError('Device/thread configuration is already active; start a new process to change it')
        return 'cuda:0' if device == 'cuda' else 'cpu'
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
        raise RuntimeError('Configure the selected physical GPU before CUDA is initialized')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu) if device == 'cuda' else ''
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(threads)
    os.environ.setdefault('MPLCONFIGDIR', str(PACKAGE_ROOT / 'outputs' / 'matplotlib'))
    os.environ.setdefault('TORCH_HOME', str(PACKAGE_ROOT / 'outputs' / 'torch_cache'))
    for name in ('MPLCONFIGDIR', 'TORCH_HOME'):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    if device == 'cuda':
        info = prepare_cuda_environment()
        if info.get('target'):
            ctypes.CDLL(info['target'], mode=ctypes.RTLD_GLOBAL)
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Applications such as the demo may have configured inter-op threads already.
        if torch.get_num_interop_threads() != 1:
            raise
    if device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('The explicitly selected physical GPU is unavailable; no automatic fallback')
        torch.cuda.set_device(0)
        print(f'Physical GPU {gpu}: {torch.cuda.get_device_name(0)}; no allocator memory cap', flush=True)
    else:
        print(f'CPU selected; threads={threads}', flush=True)
    _DEVICE_STATE = requested
    return 'cuda:0' if device == 'cuda' else 'cpu'


def resolve_data_paths(data_root=None):
    root = Path(data_root or PACKAGE_ROOT / 'examples').expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset root does not exist: {root}')
    annotation_root = root
    image_root = root
    # Accept the optional examples/data organization as well as examples itself.
    if not (root / 'annotations').is_dir() and (root.parent / 'annotations').is_dir():
        annotation_root = root.parent
    elif (root / 'data').is_dir() and not (root / 'rgb').is_dir():
        image_root = root / 'data'
    return dict(root=root, image_root=image_root,
                train=annotation_root / 'annotations' / 'train.json',
                val=annotation_root / 'annotations' / 'val.json',
                metadata=annotation_root / 'test_images.json')


def checkpoint_path(kind, checkpoint=None, training=False):
    defaults = model_paths(kind)
    path = Path(checkpoint).expanduser().resolve() if checkpoint else defaults[
        'init_checkpoint' if training else 'checkpoint']
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    return path


def _patch_pipeline(pipeline, paths):
    for transform in pipeline:
        transform_type = str(transform.get('type', '')).split('.')[-1]
        if transform_type in ('LoadRGBDImage', 'LoadGeometryRGBDImage'):
            transform['stats_file'] = str(PACKAGE_ROOT / 'assets' / 'depth_stats.json')
            transform['test_metadata'] = str(paths['metadata'])
            if transform_type == 'LoadGeometryRGBDImage':
                transform['data_root'] = str(paths['image_root'])
        for key in ('transforms', 'pipeline'):
            if isinstance(transform.get(key), list):
                _patch_pipeline(transform[key], paths)


def _patch_dataset(dataset, paths, split):
    if 'dataset' in dataset:
        _patch_dataset(dataset['dataset'], paths, split)
    elif 'datasets' in dataset:
        for child in dataset['datasets']:
            _patch_dataset(child, paths, split)
    else:
        dataset['data_root'] = str(paths['image_root'])
        dataset['ann_file'] = str(paths[split])
        dataset['data_prefix'] = dict(img='')
        dataset['test_mode'] = split != 'train'
        # Formal runs always use the complete requested split, never a smoke subset.
        dataset.pop('indices', None)
        _patch_pipeline(dataset.get('pipeline', []), paths)


def build_config(kind, data_root=None, checkpoint=None, work_dir=None,
                 training=False, resume=False):
    """Resolve all package, dataset and weight paths; no implicit dataset downloads."""
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    from mmengine.config import Config
    paths = resolve_data_paths(data_root)
    if training:
        examples = (PACKAGE_ROOT / 'examples').resolve()
        if paths['root'] == examples or examples in paths['root'].parents:
            raise ValueError('Training on the packaged demonstration examples is forbidden; supply the full train split')
        if not paths['train'].is_file() or not paths['val'].is_file():
            raise FileNotFoundError('Training requires annotations/train.json and annotations/val.json')
    cfg = Config.fromfile(str(model_paths(kind, training=training)['config']))
    cfg.data_root = str(paths['image_root']) + os.sep
    cfg.stats_file = str(PACKAGE_ROOT / 'assets' / 'depth_stats.json')
    cfg.test_metadata = str(paths['metadata'])
    for key, split in (('train_dataloader', 'train'), ('val_dataloader', 'val'),
                       ('test_dataloader', 'val')):
        if cfg.get(key):
            _patch_dataset(cfg[key]['dataset'], paths, split)
    for key in ('val_evaluator', 'test_evaluator'):
        evaluators = cfg.get(key, [])
        if not isinstance(evaluators, list):
            evaluators = [evaluators]
        for evaluator in evaluators:
            evaluator['ann_file'] = str(paths['val'])
    for key in ('train_pipeline', 'test_pipeline'):
        if cfg.get(key):
            _patch_pipeline(cfg[key], paths)
    cfg.model['backbone']['init_cfg'] = None
    cfg.model['init_cfg'] = None
    cfg.work_dir = str(Path(work_dir or PACKAGE_ROOT / 'outputs' / f'{kind}_run').expanduser().resolve())
    cfg.load_from = str(checkpoint_path(kind, checkpoint, training=training))
    cfg.resume = bool(resume)
    cfg.launcher = 'none'
    cfg.setdefault('env_cfg', {}).setdefault('mp_cfg', {})['opencv_num_threads'] = 0
    return cfg


def load_model(kind, gpu=0, device='cuda', checkpoint=None, data_root=None, threads=2):
    selected = configure_device(gpu=gpu, device=device, threads=threads)
    from mmdet.apis import init_detector
    from mmdet.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    cfg = build_config(kind, data_root=data_root, checkpoint=checkpoint)
    model = init_detector(cfg, cfg.load_from, device=selected)
    model.dataset_meta = dict(classes=('component',), palette=[(30, 200, 80)])
    model._portable_kind = kind
    model._portable_pipeline = None
    return model


def synchronize(model):
    if model.data_preprocessor.device.type == 'cuda':
        import torch
        torch.cuda.synchronize()


def infer_record(model, record, data_root, kind):
    """Return DetDataSample; timed scope includes image/depth loading through model postprocessing."""
    if kind not in ('baseline', 'improved'):
        raise ValueError('model must be baseline or improved')
    if getattr(model, '_portable_kind', kind) != kind:
        raise ValueError('The record model kind differs from the loaded checkpoint kind')
    if (int(record.get('height', 1024)), int(record.get('width', 1024))) != (1024, 1024):
        raise ValueError('This project expects original 1024 x 1024 images')
    import torch
    from mmcv.transforms import Compose
    if getattr(model, '_portable_pipeline', None) is None:
        from copy import deepcopy
        pipeline = deepcopy(model.cfg.get('test_pipeline') or model.cfg.test_dataloader.dataset.pipeline)
        # Prediction never requires labels, including when visualizing val images.
        pipeline = [step for step in pipeline
                    if str(step.get('type', '')).split('.')[-1] != 'LoadAnnotations']
        model._portable_pipeline = Compose(pipeline)
    root = resolve_data_paths(data_root)['image_root']
    required = ('file_name', 'depth_file_name', 'depth_scale_m', 'depth_invalid_code')
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f'Missing RGB-D record metadata: {missing}')
    image_path = root / record['file_name']
    depth_path = root / record['depth_file_name']
    if not image_path.is_file() or not depth_path.is_file():
        raise FileNotFoundError(f'RGB/depth files not found: {image_path}; {depth_path}')
    data = dict(img_path=str(image_path), img_id=record.get('id', record.get('image_id', 0)),
                depth_path=str(depth_path), depth_scale_m=record['depth_scale_m'],
                depth_invalid_code=record['depth_invalid_code'])
    packed = model._portable_pipeline(data)
    batch = dict(inputs=[packed['inputs']], data_samples=[packed['data_samples']])
    with torch.inference_mode():
        return model.test_step(batch)[0]


def encode_instances(result, score_threshold=.05):
    import numpy as np
    from pycocotools import mask as mask_utils
    if not 0 <= score_threshold <= 1:
        raise ValueError('score_threshold must lie in [0,1]')
    instances = result.pred_instances.cpu()
    order = instances.scores.argsort(descending=True)[:100]
    predictions = []
    for index in order.tolist():
        score = float(instances.scores[index])
        if not np.isfinite(score) or not 0 <= score <= 1 or int(instances.labels[index]) != 0:
            raise ValueError('Invalid prediction class or confidence')
        if score < score_threshold:
            continue
        mask = instances.masks[index].numpy().astype(np.uint8)
        if mask.shape != (1024, 1024):
            raise ValueError('Predicted mask must be restored to original 1024 x 1024')
        if not mask.any():
            continue
        rle = mask_utils.encode(np.asfortranarray(mask))
        rle['counts'] = rle['counts'].decode('ascii')
        predictions.append(dict(category_id=1, score=score, segmentation=rle))
    return predictions


def predict_record(model, record, data_root, kind, score_threshold=.05):
    return encode_instances(infer_record(model, record, data_root, kind), score_threshold)


def read_records(metadata):
    payload = json.loads(Path(metadata).read_text())
    records = payload['images']
    identifiers = [record['id'] for record in records]
    if not records or len(identifiers) != len(set(identifiers)):
        raise ValueError('Image metadata must be nonempty and have unique image IDs')
    return records


def device_report(model):
    import torch
    cuda = model.data_preprocessor.device.type == 'cuda'
    return dict(device=torch.cuda.get_device_name(0) if cuda else 'cpu',
                physical_gpu=_DEVICE_STATE[1] if cuda and _DEVICE_STATE else None,
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated() if cuda else None)


class _Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, value):
        self.terminal.write(value)
        self.logfile.write(value)
        self.logfile.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.terminal, name)


@contextlib.contextmanager
def command_log(work_dir, purpose, argv=None):
    """Keep the full Python/runner output while also displaying progress."""
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    path = work_dir / f'command_{stamp}.log'
    started = time.perf_counter()
    with path.open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log)):
            print('Purpose:', purpose)
            print('Command:', shlex.join([sys.executable] + (list(argv) if argv is not None else sys.argv)))
            print('Started at:', dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat())
            print('Log:', path, flush=True)
            try:
                yield path
            except BaseException as error:
                import traceback
                traceback.print_exc()
                print(f'Result: failed; {type(error).__name__}: {error}; elapsed={time.perf_counter()-started:.3f}s', flush=True)
                raise
            else:
                print(f'Result: succeeded; elapsed={time.perf_counter()-started:.3f}s', flush=True)

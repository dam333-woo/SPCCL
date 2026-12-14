"""Shared deterministic execution policy for standalone runs and seed searches."""

import os
from pathlib import Path
import subprocess
import sys

LOADER_TIMEOUT_SECONDS = 120


def experiment_fingerprint(args):
    """Hash effective settings, independent of output paths and entrypoint."""
    import hashlib
    import json
    payload = json.dumps(vars(args), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def loader_process_options(num_workers):
    """Never fork a parent that has initialized CUDA/background threads."""
    options = dict(persistent_workers=False, timeout=0)
    if num_workers > 0:
        options.update(multiprocessing_context='spawn', prefetch_factor=2,
                       timeout=LOADER_TIMEOUT_SECONDS)
    return options


def validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32 - 1]')


def process_environment(seed):
    validate_seed(seed)
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(seed)
    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    return env


def ensure_process_environment(seed, argv, *, entrypoint='train_tac.py'):
    """Hash randomization must be configured before Python starts, not at runtime."""
    env = process_environment(seed)
    if any(os.environ.get(key) != env[key]
           for key in ('PYTHONHASHSEED', 'CUBLAS_WORKSPACE_CONFIG')):
        command = [sys.executable, '-B', '-u', str(Path(__file__).with_name(entrypoint)), *argv]
        print('[reproducibility] Restarting with fixed Python hash and cuBLAS settings.', flush=True)
        raise SystemExit(subprocess.call(command, env=env))


def seed_everything(seed):
    import random
    import numpy as np
    import torch

    validate_seed(seed)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Start training through train_tac.py or train_all.py to configure cuBLAS.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Use the same attention implementation in search and standalone training.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def loader_generator(seed, validation=False):
    import torch
    return torch.Generator().manual_seed(seed + int(validation))


def worker_init_fn(worker_id):
    import random
    import numpy as np
    import torch
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def create_data_loaders(train_data, val_data, args):
    """One ordered loader policy for all training and search entrypoints."""
    from torch.utils.data import DataLoader
    common = dict(num_workers=args.num_workers, worker_init_fn=worker_init_fn,
                  drop_last=False, **loader_process_options(args.num_workers))
    train = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                       generator=loader_generator(args.seed), **common)
    val = DataLoader(val_data, batch_size=args.val_batch_size, shuffle=False,
                     generator=loader_generator(args.seed, validation=True), **common)
    return train, val


def runtime_metadata():
    import platform
    import torch
    import torchvision
    import numpy as np

    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                python_hash_seed=os.environ.get('PYTHONHASHSEED'),
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                torch_threads=torch.get_num_threads(), policy='ex2-seeded-spawn-v2',
                loader_start_method='spawn for num_workers>0',
                loader_timeout_seconds=LOADER_TIMEOUT_SECONDS)

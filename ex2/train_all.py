"""Run EX2 consensus CDS with a photo bank on configured datasets; save every epoch."""

import argparse
import faulthandler
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EX2_DIR = Path(__file__).resolve().parent
RESULT_DIR = EX2_DIR / "result"
DATASETS = ("sketchy_21", "sketchy_25", "tuberlin_random_1", "quickdraw")
SHARED_FIELDS = {
    "data_root", "device", "seed", "batch_size", "val_batch_size", "num_workers",
    "backbone", "PREC", "TEXT_CTX_INIT", "PROMPT_DEPTH", "INDEPENDENT_N_CTX",
    "memory_prompt_clusters", "proto_prompt_count", "triplet_margin", "cls_weight", "KL_weight",
    "TEMPERATURE", "weight_decay", "proto_prompt_mode", "proto_attention_heads",
    "photo_queue_size", "photo_queue_warmup_epochs", "cds_negative_mass",
}
METRICS = ("P@100", "P@200", "mAP@200", "mAP@all")


def positive_number(value, name, integer=False, allow_zero=False):
    expected = int if integer else (int, float)
    if (isinstance(value, bool) or not isinstance(value, expected)
            or not math.isfinite(value) or value < 0
            or (not allow_zero and value == 0)):
        raise ValueError("Invalid {}: {!r}".format(name, value))


def load_experiments(config_path, datasets=None, data_root=None, device=None, num_workers=None, seed=None):
    """Only lr and epochs may differ across datasets."""
    with Path(config_path).open(encoding="utf-8-sig") as stream:
        config = json.load(stream)
    if not isinstance(config, dict) or set(config) != {"shared", "datasets"}:
        raise ValueError("Config must contain exactly 'shared' and 'datasets'.")
    shared, settings = config["shared"], config["datasets"]
    # Old search snapshots retain their original M=K behavior.
    if isinstance(shared, dict) and set(shared) == SHARED_FIELDS - {"proto_prompt_count"}:
        shared["proto_prompt_count"] = shared["memory_prompt_clusters"]
    if not isinstance(shared, dict) or set(shared) != SHARED_FIELDS:
        raise ValueError("The shared keys must match ex2/experiment_config.json.")
    if not isinstance(settings, dict) or not settings:
        raise ValueError("At least one dataset must be configured.")
    if set(settings) - set(DATASETS):
        raise ValueError("Unknown datasets: {}".format(sorted(set(settings) - set(DATASETS))))
    if data_root is not None:
        shared["data_root"] = data_root
    if device is not None:
        shared["device"] = device
    if num_workers is not None:
        shared["num_workers"] = num_workers
    if seed is not None:
        shared["seed"] = seed
    if not isinstance(shared["data_root"], str) or not shared["data_root"].strip():
        raise ValueError("data_root must be a nonempty path.")
    shared["data_root"] = str(Path(shared["data_root"]).expanduser().resolve())
    for key in ("batch_size", "val_batch_size", "PROMPT_DEPTH", "INDEPENDENT_N_CTX"):
        positive_number(shared[key], key, integer=True)
    for key in ("device", "num_workers", "memory_prompt_clusters"):
        positive_number(shared[key], key, integer=True, allow_zero=True)
    positive_number(shared['proto_prompt_count'], 'proto_prompt_count', integer=True,
                    allow_zero=shared['memory_prompt_clusters'] == 0)
    if (shared['memory_prompt_clusters'] > 0 and shared['proto_prompt_mode'] == 'linear'
            and shared['proto_prompt_count'] != shared['memory_prompt_clusters']):
        raise ValueError('linear mode requires proto_prompt_count == memory_prompt_clusters; '
                         'use attention or attention_layer for independent K and M')
    for key in ("triplet_margin", "TEMPERATURE"):
        positive_number(shared[key], key)
    for key in ("cls_weight", "KL_weight", "weight_decay"):
        positive_number(shared[key], key, allow_zero=True)
    positive_number(shared["photo_queue_size"], "photo_queue_size", integer=True)
    positive_number(shared["photo_queue_warmup_epochs"], "photo_queue_warmup_epochs", integer=True, allow_zero=True)
    positive_number(shared["cds_negative_mass"], "cds_negative_mass", allow_zero=True)
    if shared["photo_queue_size"] < 2 * shared["batch_size"]:
        raise ValueError("photo_queue_size must be at least 2 * batch_size")
    if shared["cds_negative_mass"] >= 1:
        raise ValueError("cds_negative_mass must be in [0, 1)")
    from ex2.reproducibility import validate_seed
    validate_seed(shared['seed'])
    if shared["PREC"] not in ("fp16", "fp32", "amp"):
        raise ValueError("PREC must be fp16, fp32 or amp.")
    if not isinstance(shared["TEXT_CTX_INIT"], str):
        raise ValueError("TEXT_CTX_INIT must be a string.")
    # The original prompt learner hardcodes text width 512 and visual width 768.
    if shared["backbone"] not in ("ViT-B/32", "ViT-B/16"):
        raise ValueError("The original TAC prompts support ViT-B/32 and ViT-B/16.")
    if shared["PROMPT_DEPTH"] > 12:
        raise ValueError("PROMPT_DEPTH cannot exceed the backbone's 12 layers.")
    if shared["proto_prompt_mode"] not in ("linear", "attention", "attention_layer"):
        raise ValueError("proto_prompt_mode must be linear, attention or attention_layer")
    positive_number(shared["proto_attention_heads"], "proto_attention_heads", integer=True)
    if 768 % shared["proto_attention_heads"]:
        raise ValueError("proto_attention_heads must divide visual width 768")
    selected = list(settings) if datasets is None else list(datasets)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Select at least one dataset, without duplicates.")
    for name, overrides in settings.items():
        if not isinstance(overrides, dict) or set(overrides) != {"lr", "epochs"}:
            raise ValueError("{} must define only lr and epochs.".format(name))
        positive_number(overrides["lr"], name + ".lr")
        positive_number(overrides["epochs"], name + ".epochs", integer=True)
    experiments = []
    for name in selected:
        if name not in settings:
            raise ValueError("Dataset is not configured: {}".format(name))
        experiments.append(argparse.Namespace(**dict(shared, **settings[name], data_name=name)))
    return experiments


class ExcelResults:
    """One workbook per dataset/run; atomically replace it after each epoch."""

    def __init__(self, path, args):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill

        self.path = Path(path)
        self.workbook = Workbook()
        self.epochs = self.workbook.active
        self.epochs.title = "epochs"
        self.epochs.append([
            "epoch", "learning_rate", "train_loss",
            *[metric + " (%)" for metric in METRICS], "epoch_seconds",
        ])
        config = self.workbook.create_sheet("config")
        config.append(["parameter", "value"])
        for name, value in vars(args).items():
            config.append([name, value])
        config.append(["model", "ex2.modeling_tac.CustomCLIP"])
        from ex2.reproducibility import LOADER_TIMEOUT_SECONDS
        from ex2.reproducibility import experiment_fingerprint
        config.append(["config_sha256", experiment_fingerprint(args)])
        config.append(["loader_start_method", "spawn" if args.num_workers else "main_process"])
        config.append(["loader_timeout_seconds", LOADER_TIMEOUT_SECONDS if args.num_workers else 0])
        config.append(["optimizer", "AdamW (betas=0.9, 0.999)"])
        config.append(["started_at", datetime.now().isoformat(timespec="seconds")])
        for sheet in (self.epochs, config):
            sheet.freeze_panes = "A2"
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="234E70")
            sheet.row_dimensions[1].height = 24
        for column in "ABCDEFGH":
            self.epochs.column_dimensions[column].width = 20
        config.column_dimensions["A"].width = 28
        config.column_dimensions["B"].width = 64
        self.save()

    def append(self, epoch, lr, loss, metrics, seconds):
        values = [lr, loss] + [float(metrics[key]) * 100 for key in METRICS] + [seconds]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Non-finite results at epoch {}".format(epoch))
        self.epochs.append([epoch] + values)
        row = self.epochs.max_row
        for column, number_format in {1: "0", 2: "0.00E+00", 3: "0.000000",
                                      4: "0.00", 5: "0.00", 6: "0.00",
                                      7: "0.00", 8: "0.0"}.items():
            self.epochs.cell(row, column).number_format = number_format
        self.epochs.auto_filter.ref = self.epochs.dimensions
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the preceding epochs intact if writing the new workbook fails.
        with tempfile.NamedTemporaryFile(dir=self.path.parent, suffix=".xlsx", delete=False) as stream:
            temporary_path = Path(stream.name)
        try:
            self.workbook.save(temporary_path)
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


def check_dataset_paths(experiments):
    missing = []
    for args in experiments:
        for split in ("train", "val"):
            for domain in ("sketch", "photo"):
                path = Path(args.data_root) / args.data_name / split / domain
                if not path.is_dir():
                    missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing dataset directories:\n" + "\n".join(missing))


def run_experiment(args, output_path):
    # Lazy imports keep --help and --dry-run usable without CUDA/PyTorch.
    def stage(message):
        print("[startup:{}] {}".format(args.data_name, message), flush=True)

    stage("Importing NumPy/PyTorch and DataLoader")
    import torch
    import torch.nn.functional as F
    stage("Importing EX2 training/data tools (local retrieval metrics)")
    from ex2.train_tac import train, val
    from ex2.util import DomainDataset
    stage("Importing EX2 model (torchvision, CLIP tokenizer)")
    from ex2.modeling_tac import CustomCLIP, load_clip_to_cpu, configure_trainable_parameters
    from ex2.reproducibility import seed_everything, create_data_loaders, runtime_metadata, loader_process_options, experiment_fingerprint

    stage("Selecting CUDA device {}".format(args.device))
    torch.cuda.set_device(args.device)
    stage("Setting random seeds")
    seed_everything(args.seed)

    stage("Scanning training dataset")
    train_data = DomainDataset(args.data_root, args.data_name, split="train")
    stage("Scanning validation dataset")
    val_data = DomainDataset(args.data_root, args.data_name, split="val")
    if not len(train_data) or not len(val_data):
        raise ValueError("{} has an empty train or val split.".format(args.data_name))
    loader_options = loader_process_options(args.num_workers)
    stage("Creating data loaders (workers={}, method={}, timeout={}s)".format(
        args.num_workers, loader_options.get('multiprocessing_context', 'main_process'), loader_options['timeout']))
    train_loader, val_loader = create_data_loaders(train_data, val_data, args)
    stage("Effective config SHA256: {}".format(experiment_fingerprint(args)))
    stage("Loading CLIP weights on CPU: {}".format(args.backbone))
    clip_model = load_clip_to_cpu(args)
    if args.PREC in ("fp32", "amp"):
        clip_model.float()
    stage("Constructing EX2 model and moving it to CUDA")
    model = CustomCLIP(args, train_data.names.values(), clip_model).cuda(args.device)
    trainable = configure_trainable_parameters(model)
    print("Trainable parameters: {:,}".format(sum(p.numel() for p in trainable)), flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr,
                                  betas=(0.9, 0.999), weight_decay=args.weight_decay)
    triplet_criterion = torch.nn.TripletMarginWithDistanceLoss(
        distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y),
        margin=args.triplet_margin,
    )
    stage("Creating results workbook")
    writer = ExcelResults(output_path, args)
    # Record runtime/code/index identities alongside the per-epoch workbook.
    def index_digest(dataset):
        payload = [dataset.images, dataset.labels, dataset.refs, dataset.names]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()
    sources = {str(path.relative_to(EX2_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(EX2_DIR.rglob('*.py'))}
    manifest = dict(config=vars(args), runtime=runtime_metadata(), source_sha256=sources,
                    config_sha256=experiment_fingerprint(args),
                    train_index_sha256=index_digest(train_data), val_index_sha256=index_digest(val_data))
    Path(output_path).with_suffix('.manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    for epoch in range(1, args.epochs + 1):
        stage("Starting training epoch {}".format(epoch))
        started = time.perf_counter()
        loss = train(model, train_loader, optimizer, args, triplet_criterion, epoch)
        metrics, vectors = val(model, val_loader, args)
        writer.append(epoch, optimizer.param_groups[0]["lr"], loss, metrics,
                      time.perf_counter() - started)
        del vectors
        print("[{}] epoch {}/{} saved to {}".format(
            args.data_name, epoch, args.epochs, output_path), flush=True)


def main(argv=None, *, single_dataset=False):
    parser = argparse.ArgumentParser(description="Train one EX2 dataset." if single_dataset else __doc__)
    default_config = "train_tac_config.json" if single_dataset else "experiment_config.json"
    parser.add_argument("--config", type=Path, default=EX2_DIR / default_config)
    parser.add_argument("--datasets", "--dataset", nargs=1 if single_dataset else "+", choices=DATASETS,
                        help="Select one dataset." if single_dataset else "Default: run all datasets listed in the config.")
    parser.add_argument("--data-root", "--data_root", dest="data_root")
    parser.add_argument("--device", type=int)
    parser.add_argument("--seed", type=int, help="Override the config seed for reproducible training.")
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int,
                        help="Override train/validation loader workers; 0 loads in the main process.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the effective configuration without starting training.")
    cli = parser.parse_args(argv)
    try:
        experiments = load_experiments(cli.config, cli.datasets, cli.data_root, cli.device,
                                       num_workers=cli.num_workers, seed=cli.seed)
        if single_dataset and len(experiments) != 1:
            raise ValueError("train_tac.py requires exactly one dataset. Keep one dataset in its config, "
                             "select one with --dataset, or use train_all.py for multiple datasets.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    outputs = [cli.result_dir.resolve() / (args.data_name + "_seed" + str(args.seed) + "_" + run_id + ".xlsx")
               for args in experiments]
    for args, output_path in zip(experiments, outputs):
        print(json.dumps(dict(vars(args), result_file=str(output_path)),
                         ensure_ascii=False, indent=2), flush=True)
    if cli.dry_run:
        return
    from ex2.reproducibility import ensure_process_environment
    ensure_process_environment(experiments[0].seed, list(sys.argv[1:] if argv is None else argv),
                               entrypoint="train_tac.py" if single_dataset else "train_all.py")
    # Native-library faults bypass Python exceptions; dump all Python thread
    # stacks on SIGSEGV/SIGABRT so the last startup stage can be correlated.
    faulthandler.enable(all_threads=True)
    print("[startup] Checking dataset directories", flush=True)
    check_dataset_paths(experiments)
    try:
        # Direct train_tac.py execution imports torch + util before entering
        # this function. Use the same heavy-dependency order for both entrypoints.
        # Keep this below --dry-run so configuration checks stay lightweight.
        print("[startup] Preloading EX2 training/data tools (train_tac entry order)", flush=True)
        from ex2 import train_tac  # noqa: F401 -- intentionally preload dependencies
        print("[startup] Importing openpyxl", flush=True)
        import openpyxl  # noqa: F401 -- fail before expensive training if unavailable
        print("[startup] Importing torch", flush=True)
        import torch
    except ImportError as exc:
        raise RuntimeError("Use the project training environment and install ex2/requirements.txt.") from exc
    print("[startup] Python={} torch={} compiled-CUDA={} file={}".format(
        sys.version.split()[0], torch.__version__, torch.version.cuda, torch.__file__), flush=True)
    print("[startup] Checking CUDA availability", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-enabled PyTorch environment.")
    if experiments[0].device >= torch.cuda.device_count():
        raise ValueError("CUDA device index is out of range.")
    for args, output_path in zip(experiments, outputs):
        try:
            run_experiment(args, output_path)
        finally:
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

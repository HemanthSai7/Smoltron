#!/usr/bin/env python3
"""
Checkpoint Watcher and Evaluator for Nanotron Models

Watches for new nanotron checkpoints, converts to HF format, runs lighteval,
and optionally logs to W&B. Also supports direct HF Hub model names.

python run_complete_benchmarks.py \
--model Rta-AILabs/145M_24layers_checkpoint1000 \
--tasks-file ./temp/recommended_tasks.txt \
--eval-output-dir ./eval_results \
--use-wandb \ 
--wandb-project my-nanotron-evals \
--config-cls LlamaConfig \
--tokenizer-name HuggingFaceTB/SmolLM2-360M
"""

import subprocess
import json
import time
import shutil
import argparse
import tempfile
import os
from pathlib import Path
from contextlib import contextmanager
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def is_hf_hub_model(path_or_name: str) -> bool:
    """Check if string looks like a HF Hub model name (org/model)."""
    path_str = str(path_or_name)
    # HF Hub models are strings with '/' but not starting with '/' or './'
    return '/' in path_str and not path_str.startswith(('/', './', '../'))


def is_hf_checkpoint(path: Path) -> bool:
    """Check if directory is a HuggingFace checkpoint."""
    if not path.exists() or not path.is_dir():
        return False
    return (path / "config.json").exists() and (
        (path / "pytorch_model.bin").exists() or
        (path / "model.safetensors").exists() or
        (path / "model.safetensors.index.json").exists()
    )


def is_nanotron_checkpoint(path: Path) -> bool:
    """Check if directory is a nanotron checkpoint."""
    if not path.exists() or not path.is_dir():
        return False
    return (
        (path / "model_config.json").exists() and
        (path / "model").is_dir()
    )


def is_valid_checkpoint(path: Path) -> bool:
    """Check if directory is either a nanotron or HF checkpoint."""
    return is_nanotron_checkpoint(path) or is_hf_checkpoint(path)


def get_checkpoints(checkpoint_dir: Path) -> set:
    """Get all valid checkpoint names in directory."""
    if not checkpoint_dir.exists():
        return set()
    return {
        item.name for item in checkpoint_dir.iterdir()
        if item.is_dir() and is_valid_checkpoint(item)
    }


def get_checkpoint_metadata(checkpoint_path: Path) -> dict:
    """Read checkpoint metadata (step, tokens, samples)."""
    # Try nanotron metadata first
    metadata_file = checkpoint_path / "checkpoint_metadata.json"
    if metadata_file.exists():
        with open(metadata_file) as f:
            metas = json.load(f).get("metas", {})
        
        return {
            "train_step": metas.get("last_train_step", 0),
            "consumed_tokens": metas.get("consumed_tokens_total", 0),
            "consumed_samples": metas.get("consumed_train_samples", 0),
        }
    
    # For HF checkpoints, try to extract from training_args.json if exists
    training_args_file = checkpoint_path / "training_args.bin"
    if training_args_file.exists():
        try:
            import torch
            training_args = torch.load(training_args_file)
            return {
                "train_step": getattr(training_args, 'global_step', 0),
                "consumed_tokens": 0,  # Not always available
                "consumed_samples": 0,
            }
        except:
            pass
    
    return {}


@contextmanager
def get_hf_model_path(checkpoint_path: Path, checkpoint_name: str, 
                      save_models: bool, hf_output_dir: Path):
    """
    Context manager for HF model path.
    If checkpoint is already HF format, yield it directly.
    Otherwise, create temp dir or save path for conversion.
    """
    # If already HF format, use it directly
    if is_hf_checkpoint(checkpoint_path):
        logger.info(f"Checkpoint is already in HF format, using directly")
        yield checkpoint_path
        return
    
    # Otherwise, manage conversion output path
    if save_models:
        path = hf_output_dir / f"hf_{checkpoint_name}"
        path.mkdir(parents=True, exist_ok=True)
        yield path
    else:
        with tempfile.TemporaryDirectory(prefix=f"hf_{checkpoint_name}_") as tmpdir:
            yield Path(tmpdir)


def convert_to_hf(checkpoint_path: Path, save_path: Path, tokenizer: str, config_cls: str) -> bool:
    """Convert nanotron checkpoint to HuggingFace format."""
    script = Path(__file__).parent.parent / "examples/llama/convert_nanotron_to_hf.py"
    
    if not script.exists():
        logger.error(f"Conversion script not found: {script}")
        return False
    
    cmd = [
        "torchrun", "--nproc_per_node=1", str(script),
        f"--checkpoint_path={checkpoint_path}",
        f"--save_path={save_path}",
        f"--tokenizer_name={tokenizer}",
        f"--config_cls={config_cls}",
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"✓ Converted {checkpoint_path.name}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Conversion failed:\n{e.stderr}")
        return False


def upload_results_to_wandb(output_dir: Path, run_name: str):
    """Upload evaluation results JSON files to wandb."""
    try:
        import wandb
        
        # Find the most recent results JSON file
        results_dir = output_dir / "results"
        if not results_dir.exists():
            logger.warning(f"Results directory not found: {results_dir}")
            return
        
        # Find all JSON files recursively
        json_files = list(results_dir.rglob("*.json"))
        if not json_files:
            logger.warning(f"No JSON result files found in {results_dir}")
            return
        
        # Get the most recent JSON file
        latest_json = max(json_files, key=lambda p: p.stat().st_mtime)
        logger.info(f"Uploading results to W&B: {latest_json.name}")
        
        # Load the results
        with open(latest_json) as f:
            results_data = json.load(f)
        
        # Log results as a wandb artifact
        if wandb.run is not None:
            artifact = wandb.Artifact(
                name=f"eval-results-{run_name.replace('/', '-')}",
                type="evaluation",
                description=f"Evaluation results for {run_name}"
            )
            artifact.add_file(str(latest_json))
            wandb.log_artifact(artifact)
            
            # Create a W&B Table for detailed metrics
            try:
                table = wandb.Table(columns=["Task", "Metric", "Value", "Stderr"])
                
                if "results" in results_data:
                    for task_name, task_metrics in results_data["results"].items():
                        # Skip 'all' key for the table rows, keeping it for summary
                        if task_name == "all":
                            continue
                            
                        for metric_name, value in task_metrics.items():
                            # skip stderr keys as they are handled with the main metric
                            if metric_name.endswith("_stderr"):
                                continue
                            
                            # check if there is a corresponding stderr
                            stderr_val = task_metrics.get(f"{metric_name}_stderr", None)
                            
                            # Add row
                            table.add_data(task_name, metric_name, value, stderr_val)
                
                wandb.log({"eval_results_table": table})
                logger.info("✓ Evaluation table uploaded to W&B")
            except Exception as e:
                logger.error(f"Failed to create/upload W&B table: {e}")

            # Also log the summary metrics
            if "results" in results_data and "all" in results_data["results"]:
                wandb.log({f"eval/{k}": v for k, v in results_data["results"]["all"].items()})
            
            logger.info("✓ Results artifact uploaded to W&B")
        else:
            logger.warning("W&B run not initialized, skipping upload")
            
    except ImportError:
        logger.warning("wandb not installed, skipping results upload")
    except Exception as e:
        logger.error(f"Failed to upload results to W&B: {e}")


def load_tasks_from_file(tasks_file: Path) -> str:
    """Load tasks from file and return as comma-separated string."""
    if not tasks_file.exists():
        logger.error(f"Tasks file not found: {tasks_file}")
        return ""
    
    tasks = []
    with open(tasks_file) as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if line and not line.startswith('#'):
                tasks.append(line)
    
    return ','.join(tasks)


def run_lighteval(model_path_or_name: str, output_dir: Path, tasks: str,
                  max_samples: int = None, use_wandb: bool = False, run_name: str = None) -> bool:
    """Run lighteval accelerate on the model (local path or HF Hub name)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not tasks:
        logger.error("No tasks provided")
        return False
    
    # Build command: lighteval accelerate MODEL_ARGS TASKS [OPTIONS]
    cmd = [
        "lighteval", "accelerate",
        f"model_name={model_path_or_name}",
        tasks,
        f"--output-dir={output_dir}",
    ]
    
    if max_samples:
        cmd.append(f"--max-samples={max_samples}")
    if use_wandb:
        cmd.append("--wandb")
    
    # Set wandb run name if provided
    env = os.environ.copy()
    if run_name and use_wandb:
        env["WANDB_RUN_NAME"] = run_name
        logger.info(f"W&B run name: {run_name}")
    
    try:
        logger.info(f"Running lighteval on: {model_path_or_name}")
        subprocess.run(cmd, check=True, env=env)
        logger.info("✓ Evaluation complete")
        
        # Upload results to wandb if enabled
        if use_wandb:
            upload_results_to_wandb(output_dir, run_name or model_path_or_name)
        
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Evaluation failed: {e}")
        return False


def evaluate_checkpoint(checkpoint_path: Path, args) -> bool:
    """Evaluate a single checkpoint: convert (if needed) → eval → cleanup."""
    name = checkpoint_path.name
    logger.info(f"\n{'='*60}\nEVALUATING: {name}\n{'='*60}")
    
    # Detect checkpoint type
    is_hf = is_hf_checkpoint(checkpoint_path)
    is_nanotron = is_nanotron_checkpoint(checkpoint_path)
    
    if is_hf:
        logger.info(f"Type: HuggingFace checkpoint (no conversion needed)")
    elif is_nanotron:
        logger.info(f"Type: Nanotron checkpoint (will convert)")
    else:
        logger.error(f"Unknown checkpoint format")
        return False
    
    # Log metadata
    meta = get_checkpoint_metadata(checkpoint_path)
    if meta:
        logger.info(f"Step: {meta['train_step']}, Tokens: {meta['consumed_tokens']:,}")
    
    # Create meaningful run name
    run_name = name
    if meta and meta.get('train_step'):
        run_name = f"{name}_step{meta['train_step']}"
    
    # Load tasks from file
    tasks = load_tasks_from_file(args.tasks_file)
    if not tasks:
        logger.error(f"No valid tasks found in {args.tasks_file}")
        return False
    
    # Get HF model path (either existing or converted)
    with get_hf_model_path(checkpoint_path, name, args.save_hf_models, args.hf_output_dir) as hf_path:
        # Convert only if nanotron checkpoint
        if is_nanotron and hf_path != checkpoint_path:
            if not convert_to_hf(checkpoint_path, hf_path, args.tokenizer_name, args.config_cls):
                return False
        
        # Run evaluation with meaningful run name
        eval_dir = args.eval_output_dir / name
        if not run_lighteval(str(hf_path), eval_dir, tasks, args.max_samples, args.use_wandb, run_name):
            return False
    
    logger.info(f"✓ Successfully evaluated {name}")
    return True


def evaluate_hf_hub_model(model_name: str, args) -> bool:
    """Evaluate a HuggingFace Hub model directly (no conversion needed)."""
    # Sanitize model name for use as directory name
    safe_name = model_name.replace('/', '_')
    
    logger.info(f"\n{'='*60}\nEVALUATING HF HUB MODEL: {model_name}\n{'='*60}")
    logger.info(f"Type: HuggingFace Hub model (no conversion needed)")
    
    # Create meaningful run name from model name
    run_name = model_name.replace('/', '-')
    
    # Load tasks from file
    tasks = load_tasks_from_file(args.tasks_file)
    if not tasks:
        logger.error(f"No valid tasks found in {args.tasks_file}")
        return False
    
    # Run evaluation directly on HF Hub model with meaningful run name
    eval_dir = args.eval_output_dir / safe_name
    if not run_lighteval(model_name, eval_dir, tasks, args.max_samples, args.use_wandb, run_name):
        return False
    
    logger.info(f"✓ Successfully evaluated {model_name}")
    return True


def load_processed_checkpoints(state_file: Path) -> set:
    """Load set of already processed checkpoints."""
    if not state_file.exists():
        return set()
    with open(state_file) as f:
        return set(json.load(f))


def save_processed_checkpoints(state_file: Path, checkpoints: set):
    """Save set of processed checkpoints."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with open(state_file, 'w') as f:
        json.dump(sorted(checkpoints), f, indent=2)


def watch_and_evaluate(args):
    """Main loop: watch for new checkpoints and evaluate them."""
    if not args.checkpoint_dir.exists():
        logger.error(f"Checkpoint directory not found: {args.checkpoint_dir}")
        return
    
    if not args.tasks_file.exists():
        logger.error(f"Tasks file not found: {args.tasks_file}")
        return
    
    logger.info(f"Watching: {args.checkpoint_dir}")
    logger.info(f"Tasks file: {args.tasks_file}")
    logger.info(f"Mode: {'Run once' if args.run_once else f'Polling every {args.poll_interval}s'}")
    
    state_file = args.eval_output_dir / ".processed_checkpoints.json"
    processed = load_processed_checkpoints(state_file)
    logger.info(f"Already processed: {len(processed)} checkpoints")
    
    try:
        while True:
            current = get_checkpoints(args.checkpoint_dir)
            new = current - processed
            
            if new:
                # Sort numerically if possible
                sorted_new = sorted(new, key=lambda x: int(x) if x.isdigit() else float('inf'))
                logger.info(f"Found {len(sorted_new)} new checkpoint(s): {sorted_new}")
                
                for name in sorted_new:
                    if evaluate_checkpoint(args.checkpoint_dir / name, args):
                        processed.add(name)
                        save_processed_checkpoints(state_file, processed)
            
            if args.run_once:
                logger.info("Run-once mode: exiting")
                break
            
            time.sleep(args.poll_interval)
    
    except KeyboardInterrupt:
        logger.info("\nShutting down...")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate nanotron/HF checkpoints or HF Hub models with lighteval",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Two modes: watch checkpoints OR evaluate single model
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--checkpoint-dir", type=Path,
                           help="Directory with nanotron/HF checkpoints (watch mode)")
    mode_group.add_argument("--model", type=str,
                           help="HF Hub model name or local path (single eval mode)")
    
    # Common arguments
    parser.add_argument("--tasks-file", type=Path, required=True,
                        help="Path to tasks file (e.g., recommended_tasks.txt)")
    parser.add_argument("--eval-output-dir", type=Path, default=Path("./eval_results"),
                        help="Where to save evaluation results")
    parser.add_argument("--hf-output-dir", type=Path, default=Path("./hf_models"),
                        help="Where to save converted HF models (if --save-hf-models)")
    
    # Conversion (only used for nanotron checkpoints)
    parser.add_argument("--save-hf-models", action="store_true",
                        help="Keep converted HF models (default: delete after eval)")
    parser.add_argument("--tokenizer-name", type=str, default="HuggingFaceTB/cosmo2-tokenizer",
                        help="Tokenizer for nanotron conversion")
    parser.add_argument("--config-cls", type=str, default="LlamaConfig",
                        choices=["LlamaConfig", "Qwen2Config"],
                        help="Config class for nanotron conversion")
    
    # Evaluation
    parser.add_argument("--max-samples", type=int, help="Max samples per task (for testing)")
    
    # W&B
    parser.add_argument("--use-wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--wandb-project", type=str, help="W&B project name")
    
    # Watching (only for checkpoint-dir mode)
    parser.add_argument("--poll-interval", type=int, default=60,
                        help="Seconds between polls (watch mode only)")
    parser.add_argument("--run-once", action="store_true",
                        help="Evaluate once and exit (watch mode only)")
    
    args = parser.parse_args()
    
    # Setup W&B
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    
    # Create output directories
    args.eval_output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_hf_models:
        args.hf_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Start
    print(f"\n{'='*60}")
    print("CHECKPOINT EVALUATOR")
    print(f"{'='*60}")
    
    if args.model:
        # Single model evaluation mode
        print(f"Mode: Single model evaluation")
        print(f"Model: {args.model}")
        print(f"Tasks: {args.tasks_file}")
        print(f"Output: {args.eval_output_dir}")
        print(f"W&B: {args.use_wandb}{f' ({args.wandb_project})' if args.wandb_project else ''}")
        print(f"{'='*60}\n")
        
        # Check if it's a HF Hub model or local path
        if is_hf_hub_model(args.model):
            evaluate_hf_hub_model(args.model, args)
        else:
            # Local path
            model_path = Path(args.model)
            if not model_path.exists():
                logger.error(f"Model path does not exist: {model_path}")
                return
            evaluate_checkpoint(model_path, args)
    else:
        # Checkpoint directory watching mode
        print(f"Mode: Watch checkpoints")
        print(f"Checkpoints: {args.checkpoint_dir}")
        print(f"Tasks: {args.tasks_file}")
        print(f"Output: {args.eval_output_dir}")
        print(f"Save HF: {args.save_hf_models}")
        print(f"W&B: {args.use_wandb}{f' ({args.wandb_project})' if args.wandb_project else ''}")
        print(f"{'='*60}\n")
        
        watch_and_evaluate(args)


if __name__ == "__main__":
    main()
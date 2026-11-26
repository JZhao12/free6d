"""Unit tests for shell scripts, Hydra configs, CLI arg validation, and module import safety (pure CPU)."""
import glob
import inspect
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import get_object, instantiate
from omegaconf import OmegaConf

import run_pose

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
SCRIPTS_DIR = os.path.join(REPO_ROOT, "src", "scripts")


class TestShellScripts(unittest.TestCase):
    def test_bash_syntax_all_scripts(self):
        scripts = sorted(glob.glob(os.path.join(SCRIPTS_DIR, "*.sh")))
        self.assertGreater(len(scripts), 0, "No .sh scripts found under src/scripts/")
        for script in scripts:
            proc = subprocess.run(
                ["bash", "-n", script],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"bash -n failed for {script}:\n{proc.stderr}",
            )

    def test_run_bop_dataset_rejects_invalid_mode(self):
        script = os.path.join(SCRIPTS_DIR, "run_bop_dataset.sh")
        for bad_mode in ("smok", "invalid", "FULL"):
            proc = subprocess.run(
                ["bash", script, "ycbv", bad_mode],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(
                proc.returncode,
                0,
                f"run_bop_dataset.sh unexpectedly accepted invalid MODE='{bad_mode}'",
            )
            combined = proc.stderr + proc.stdout
            self.assertIn("ERROR", combined)


class TestHydraConfigs(unittest.TestCase):
    def _compose(self, config_name, overrides=None):
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
                cfg = compose(config_name=config_name, overrides=overrides or [])
            OmegaConf.resolve(cfg)
            return cfg
        finally:
            GlobalHydra.instance().clear()

    def test_compose_run_inference_yaml(self):
        cfg = self._compose("run_inference.yaml", overrides=["dataset_name=ycbv"])
        self.assertEqual(cfg.dataset_name, "ycbv")
        self.assertEqual(cfg.model.segmentor_model.sam.device, "cuda")
        self.assertIn("descriptor_model", cfg.model)
        # Cleaned-up unused keys must not remain
        self.assertNotIn("log_interval", cfg.model)
        self.assertNotIn("descriptor_width_size", cfg.model.descriptor_model)
        self.assertNotIn("chunk_size", cfg.model.matching_config.metric)
        self.assertNotIn("batch_size", cfg.machine)
        self.assertNotIn("dryrun", cfg.machine)
        self.assertNotIn("source_url", cfg.data)
        self.assertNotIn("unzip_mode", cfg.data)

    def test_compose_inference_custom_yaml(self):
        cfg = self._compose("inference_custom.yaml")
        self.assertIsNone(cfg.save_dir)
        self.assertEqual(cfg.model.segmentor_model.sam.device, "cuda")
        self.assertGreater(int(cfg.model.descriptor_model.image_size), 0)

    def test_compose_render_yaml(self):
        cfg = self._compose("render.yaml", overrides=["dataset_name=ycbv"])
        self.assertEqual(cfg.dataset_name, "ycbv")
        self.assertEqual(cfg.level, 2)

    def test_hydra_targets_and_instantiate_compatibility(self):
        hydra_meta = {"_target_", "_convert_", "_recursive_", "_partial_", "_args_"}

        def check_target(node, skip_keys=()):
            obj = get_object(node._target_)
            sig = inspect.signature(obj.__init__ if inspect.isclass(obj) else obj)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            provided = {
                k for k in node.keys() if k not in hydra_meta and k not in skip_keys
            }
            if not has_var_kw:
                extra = provided - set(params.keys())
                self.assertFalse(extra, f"{node._target_} unexpected config keys: {extra}")
            required = {
                name
                for name, p in params.items()
                if name != "self"
                and p.default is inspect.Parameter.empty
                and p.kind
                in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            missing = required - provided - set(skip_keys)
            self.assertFalse(missing, f"{node._target_} missing required config keys: {missing}")

        for cfg_name, overrides in (
            ("run_inference.yaml", ["dataset_name=ycbv"]),
            ("inference_custom.yaml", []),
            ("render.yaml", ["dataset_name=ycbv"]),
        ):
            cfg = self._compose(cfg_name, overrides=overrides)
            check_target(cfg.model)
            check_target(cfg.model.segmentor_model)
            check_target(cfg.model.segmentor_model.sam)
            check_target(cfg.model.descriptor_model)
            check_target(cfg.model.matching_config.metric)
            metric = instantiate(cfg.model.matching_config.metric)
            self.assertEqual(metric.metric, "cosine")
            if "data" in cfg:
                check_target(cfg.data.reference_dataloader, skip_keys=("pbr",))
                check_target(cfg.data.query_dataloader)
            if "machine" in cfg:
                check_target(cfg.machine.trainer)
                trainer = instantiate(cfg.machine.trainer)
                self.assertEqual(type(trainer).__name__, "Trainer")


class TestCLIArgValidation(unittest.TestCase):
    def _parse_run_pose(self, cli_args):
        with mock.patch.object(sys, "argv", ["run_pose.py", "--dataset", "ycbv"] + cli_args):
            return run_pose.parse_args()

    def test_run_pose_valid_defaults(self):
        args = self._parse_run_pose([])
        self.assertEqual(args.dataset, "ycbv")
        self.assertEqual(args.n_hyp, 1)

    def test_run_pose_invalid_args_rejected(self):
        invalid_cases = [
            ["--n_hyp", "0"],
            ["--n_hyp", "-2"],
            ["--layers", ""],
            ["--layers", " , "],
            ["--layers", "-1"],
            ["--crop_pad", "0"],
            ["--crop_pad", "-0.5"],
            ["--topk", "0"],
            ["--pnp_thr", "0"],
            ["--pnp_iters", "0"],
            ["--min_inliers", "3"],
        ]
        for bad_args in invalid_cases:
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(SystemExit) as ctx:
                    # Silence argparse stderr spam during expected error tests
                    with mock.patch("sys.stderr"):
                        self._parse_run_pose(bad_args)
                self.assertNotEqual(ctx.exception.code, 0)

    def test_inference_custom_conf_threshold_and_legacy_alias(self):
        script_path = os.path.join(SCRIPTS_DIR, "inference_custom.py")
        probe = (
            "import argparse, json, runpy, sys\n"
            "_orig = argparse.ArgumentParser.parse_args\n"
            "def _hook(self, *a, **kw):\n"
            "    ns = _orig(self, *a, **kw)\n"
            "    print(json.dumps({'conf_threshold': ns.conf_threshold}))\n"
            "    sys.exit(0)\n"
            "argparse.ArgumentParser.parse_args = _hook\n"
            "sys.argv = ['inference_custom.py'] + sys.argv[1:]\n"
            f"runpy.run_path({script_path!r}, run_name='__main__')\n"
        )
        env = dict(os.environ, PYTHONPATH=REPO_ROOT, CUDA_VISIBLE_DEVICES="")
        for flag, val in (("--conf_threshold", 0.73), ("--confg_threshold", 0.61)):
            proc = subprocess.run(
                [sys.executable, "-c", probe, flag, str(val)],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Flag {flag} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
            )
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertAlmostEqual(parsed["conf_threshold"], val, places=6)

    def test_ablate_sam2_ycbv_importable_without_gpu(self):
        env = dict(os.environ, PYTHONPATH=REPO_ROOT, CUDA_VISIBLE_DEVICES="")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import src.scripts.ablate_sam2_ycbv as m; assert callable(getattr(m, 'main', None))",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Importing src.scripts.ablate_sam2_ycbv failed without GPU:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()

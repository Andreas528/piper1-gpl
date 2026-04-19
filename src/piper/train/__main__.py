import logging
import pathlib
import torch

if hasattr(torch.serialization, 'add_safe_globals'):
    torch.serialization.add_safe_globals([pathlib.PosixPath])

from lightning.pytorch.cli import LightningCLI
from .vits.dataset import VitsDataModule
from .vits.lightning import VitsModel

from lightning.pytorch.cli import LightningCLI

from .vits.dataset import VitsDataModule
from .vits.lightning import VitsModel

from lightning.pytorch.loggers import MLFlowLogger, TensorBoardLogger



_LOGGER = logging.getLogger(__package__)

_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

class VitsLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.link_arguments("data.batch_size", "model.batch_size")
        parser.link_arguments("data.num_symbols", "model.num_symbols")
        parser.link_arguments("model.num_speakers", "data.num_speakers")
        parser.link_arguments("model.sample_rate", "data.sample_rate")
        parser.link_arguments("model.filter_length", "data.filter_length")
        parser.link_arguments("model.hop_length", "data.hop_length")
        parser.link_arguments("model.win_length", "data.win_length")
        parser.link_arguments("model.segment_size", "data.segment_size")


def main():
    logging.basicConfig(level=logging.INFO)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    tb_logger = TensorBoardLogger("tb_logs")

    mlflow_logger = MLFlowLogger(
        experiment_name="piper-training", 
        tracking_uri="file:./mlruns", 
        run_name="test_run")

    _cli = VitsLightningCLI(
        VitsModel,
        VitsDataModule,
        trainer_defaults={
            "logger": [mlflow_logger, tb_logger],
            "max_epochs": -1},
            save_config_kwargs={"overwrite": True},
    )

# -----------------------------------------------------------------------------


if __name__ == "__main__":
    main()

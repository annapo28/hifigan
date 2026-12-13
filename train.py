import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="hifigan")
def main(config):
    """Train and validate HiFi-GAN."""
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    dataloaders = get_dataloaders(config)

    model = instantiate(config.model).to(device)
    discriminator = torch.nn.ModuleList(
        [instantiate(cfg) for cfg in config.discriminator.values()]
    ).to(device)
    mel_transform = instantiate(
        config.transforms.instance_transforms.train.get_spectrogram
    ).to(device)
    logger.info(model)

    loss_function = instantiate(config.loss_function).to(device)

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = instantiate(config.optimizer, params=trainable_params)
    lr_scheduler = instantiate(config.lr_scheduler, optimizer=optimizer)
    optimizer_d = instantiate(config.optimizer_d, params=discriminator.parameters())
    lr_scheduler_d = instantiate(config.lr_scheduler, optimizer=optimizer_d)

    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        discriminator=discriminator,
        optimizer_d=optimizer_d,
        lr_scheduler_d=lr_scheduler_d,
        mel_transform=mel_transform,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()

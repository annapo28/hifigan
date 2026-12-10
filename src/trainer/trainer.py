import torch

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()
            self.optimizer_d.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        # HiFi-GAN, Section 2.1: "The generator and discriminators are trained
        # adversarially"
        real_outputs = self._discriminate(batch["audio"])
        fake_outputs = self._discriminate(batch["audio_pred"].detach())
        batch.update(self.criterion.discriminator(real_outputs, fake_outputs))

        if self.is_train:
            batch["discriminator_loss"].backward()
            self.optimizer_d.step()
            self.optimizer_d.zero_grad(set_to_none=True)

        self.discriminator.requires_grad_(False)
        try:
            with torch.no_grad():
                real_outputs = self._discriminate(batch["audio"])
                batch["mel_target"] = self.mel_transform(batch["audio"].squeeze(1))
            fake_outputs = self._discriminate(batch["audio_pred"])
            batch["mel_pred"] = self.mel_transform(batch["audio_pred"].squeeze(1))
            batch.update(self.criterion(real_outputs, fake_outputs, **batch))

            if self.is_train:
                batch["loss"].backward()
                self._clip_grad_norm()
                self.optimizer.step()
        finally:
            self.discriminator.requires_grad_(True)

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _discriminate(self, audio):
        return [output for model in self.discriminator for output in model(audio)]

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        sample_rate = self.mel_transform.mel_spectrogram.sample_rate
        self.writer.add_audio("audio", batch["audio"][0], sample_rate=sample_rate)
        self.writer.add_audio(
            "audio_pred", batch["audio_pred"][0], sample_rate=sample_rate
        )
        self.writer.add_image(
            "mel_target", batch["mel_target"][0].detach().cpu().numpy()
        )
        self.writer.add_image("mel_pred", batch["mel_pred"][0].detach().cpu().numpy())

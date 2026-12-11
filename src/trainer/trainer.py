from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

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
        if mode != "train":
            self._log_utterances(mode)
            return

        sample_rate = self.mel_transform.mel_spectrogram.sample_rate
        self.writer.add_audio("audio", batch["audio"][0], sample_rate=sample_rate)
        self.writer.add_audio(
            "audio_pred", batch["audio_pred"][0], sample_rate=sample_rate
        )
        self.writer.add_image(
            "mel_target", batch["mel_target"][0].detach().cpu().numpy()
        )
        self.writer.add_image("mel_pred", batch["mel_pred"][0].detach().cpu().numpy())

    @torch.no_grad()
    def _log_utterances(self, mode):
        dataset = self.evaluation_dataloaders[mode].dataset
        sample_rate = self.mel_transform.mel_spectrogram.sample_rate
        hop_length = self.mel_transform.mel_spectrogram.hop_length
        for record in dataset._index[:3]:
            name = Path(record["path"]).stem
            audio = dataset.load_audio(record["path"]).to(self.device)
            padded = F.pad(audio, (0, (-audio.shape[-1]) % hop_length))
            mel = self.mel_transform(padded)[..., : padded.shape[-1] // hop_length]
            prediction = self.model(mel)["audio_pred"][0]
            prediction = prediction[..., : audio.shape[-1]]

            for label, waveform in (("target", audio), ("prediction", prediction)):
                self.writer.add_audio(
                    f"{name}/{label}", waveform, sample_rate=sample_rate
                )

            fig, axes = plt.subplots(2, 2, figsize=(12, 6))
            try:
                for row, (label, waveform) in enumerate(
                    (("target", audio), ("prediction", prediction))
                ):
                    values = waveform.squeeze(0).cpu().numpy()
                    axes[row, 0].plot(np.arange(len(values)) / sample_rate, values)
                    axes[row, 0].set(title=label, xlabel="Time (s)", ylim=(-1, 1))
                    axes[row, 1].imshow(
                        self.mel_transform(waveform)[0].cpu().numpy(),
                        origin="lower",
                        aspect="auto",
                        vmin=-11.5129251,
                        vmax=3,
                        extent=(0, len(values) / sample_rate, 0, mel.shape[-2]),
                    )
                    axes[row, 1].set(xlabel="Time (s)", ylabel="Mel bin")
                fig.tight_layout()
                fig.canvas.draw()
                self.writer.add_image(
                    f"{name}/comparison", np.asarray(fig.canvas.buffer_rgba()).copy()
                )
            finally:
                plt.close(fig)

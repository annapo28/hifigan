class WandBWriter:
    """Class for experiment tracking via WandB."""

    def __init__(
        self,
        logger,
        project_config,
        project_name,
        entity=None,
        run_id=None,
        run_name=None,
        mode="online",
        **kwargs,
    ):
        """API key is expected to be provided by the user in the terminal."""
        try:
            import wandb

            if mode == "online":
                wandb.login()

            self.run_id = run_id

            wandb.init(
                project=project_name,
                entity=entity,
                config=project_config,
                name=run_name,
                resume="allow",
                id=self.run_id,
                mode=mode,
                save_code=kwargs.get("save_code", False),
            )
            self.wandb = wandb

        except ImportError:
            logger.warning("For use wandb install it via \n\t pip install wandb")

        self.step = 0
        self.mode = ""

    def set_step(self, step, mode="train"):
        """Define current step and mode for the tracker."""
        self.mode = mode
        self.step = step

    def _object_name(self, object_name):
        """Append the partition name to a logged object."""
        return f"{object_name}_{self.mode}"

    def add_checkpoint(self, checkpoint_path, save_dir):
        """Log checkpoints to the experiment tracker."""
        self.wandb.save(checkpoint_path, base_path=save_dir)

    def add_scalar(self, scalar_name, scalar):
        """Log a scalar to the experiment tracker."""
        self.wandb.log(
            {
                self._object_name(scalar_name): scalar,
            },
            step=self.step,
        )

    def add_image(self, image_name, image):
        """Log an image to the experiment tracker."""
        self.wandb.log(
            {self._object_name(image_name): self.wandb.Image(image)}, step=self.step
        )

    def add_audio(self, audio_name, audio, sample_rate=None):
        """Log an audio to the experiment tracker."""
        audio = audio.detach().cpu().numpy().T
        self.wandb.log(
            {
                self._object_name(audio_name): self.wandb.Audio(
                    audio, sample_rate=sample_rate
                )
            },
            step=self.step,
        )

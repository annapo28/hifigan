import csv
import math
from pathlib import Path

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate
from speechbrain.inference.TTS import Tacotron2
from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment

from src.utils.init_utils import set_random_seed


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
@torch.inference_mode()
def main(config):
    set_random_seed(config.inferencer.seed)

    device = config.inferencer.device

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        config.inferencer.from_pretrained, map_location="cpu", weights_only=False
    )
    generator = instantiate(checkpoint["config"].model).to(device).eval()
    generator.load_state_dict(checkpoint["state_dict"])
    mel_config = checkpoint["config"].transforms.instance_transforms.train
    sample_rate = mel_config["get_spectrogram"].sample_rate
    del checkpoint

    acoustic_model = Tacotron2.from_hparams(
        source=config.acoustic_model,
        savedir=config.acoustic_cache,
        run_opts={"device": device},
    )
    acoustic_model.hparams.model.decoder.max_decoder_steps = config.max_decoder_steps

    if config.text is not None:
        records = [{"id": "text", "text": config.text}]
    else:
        records = instantiate(config.datasets.test)

    output = Path(config.inferencer.save_path)
    output.mkdir(parents=True, exist_ok=True)
    metrics = []

    for record in records:
        mel, lengths, _ = acoustic_model.encode_text(record["text"])
        mel = mel[..., : int(lengths[0])]
        audio = generator(mel)["audio_pred"][0, 0].cpu()

        path = output / f"{record['id']}.wav"
        sf.write(path, audio.numpy(), sample_rate, subtype="FLOAT")
        print(path)

        if config.calculate_mos:
            chunks = torch.tensor_split(
                audio, max(1, math.ceil(len(audio) / (8 * sample_rate)))
            )
            mos = sum(
                non_intrusive_speech_quality_assessment(chunk, sample_rate)[0].item()
                * len(chunk)
                for chunk in chunks
            ) / len(audio)
            metrics.append({"id": record["id"], "nisqa_mos": mos})

    if metrics:
        with (output / "metrics.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["id", "nisqa_mos"])
            writer.writeheader()
            writer.writerows(metrics)
        print(
            f"NISQA MOS: {sum(row['nisqa_mos'] for row in metrics) / len(metrics):.4f}"
        )


if __name__ == "__main__":
    main()

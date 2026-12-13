# HiFi-GAN

[HiFi-GAN](https://arxiv.org/abs/2010.05646) trained on LJSpeech for [DLA HW3](https://github.com/markovka17/dla/tree/2026/hw3_nv). Full TTS uses pretrained Tacotron2 from SpeechBrain.

[Report](https://forge.coreweave.com/wandb/anyapp2812/hifigan_hw/reports/-HiFi-GAN--VmlldzoxODQzNDQwMQ) · [Training logs](https://wandb.ai/anyapp2812/hifigan_hw/runs/a1n3wxpk) · [Demo](demo.ipynb) ([Colab](https://colab.research.google.com/github/annapo28/hifigan/blob/main/demo.ipynb))

## Installation

Python 3.13. Run commands from the repository root in an isolated environment:

```bash
git clone https://github.com/annapo28/hifigan.git
cd hifigan
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pre-commit install
```

Download the checkpoint, training config, logs and environment snapshot:

```bash
resources_url="https://disk.yandex.ru/d/71tZ7Qx6VqtFgg"
python download.py "$resources_url" saved/hifigan/model_best.pth --path /model_best-2.pth
for file in config.yaml info.log environment.txt; do
  python download.py "$resources_url" "saved/hifigan/$file" --path "/$file"
done
```

Tacotron2 and NISQA weights are downloaded automatically on the first synthesis run.

## Inference

Download the sample dataset and synthesize its transcriptions:

```bash
python download.py https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww data/test.zip --extract data/test
python synthesize.py \
  datasets.test.data_dir=data/test/test_data \
  inferencer.save_path=data/saved/test
```

For another dataset, set `datasets.test.data_dir` to a directory containing `transcriptions/<id>.txt`, with one utterance per file. Results are saved as `data/saved/test/<id>.wav`; NISQA scores are saved in `data/saved/test/metrics.csv`, and their mean is printed.

To synthesize your own text:

```bash
python synthesize.py \
  'text="The quick brown fox jumps over the lazy dog."' \
  inferencer.save_path=data/saved/prompt
```

The audio is saved to `data/saved/prompt/text.wav`. Use [demo.ipynb](demo.ipynb) to run both examples and listen to the results in Colab.

## Training

Download [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) and extract it to `data/datasets/LJSpeech-1.1`, containing `metadata.csv` and `wavs/`.

```bash
wandb login
python train.py \
  trainer.device=cuda \
  dataloader.batch_size=2 \
  trainer.save_period=20 \
  writer.run_name=hifigan_train \
  writer.mode=online
```

The run uses 100 epochs of 500 steps. New checkpoints are saved to `saved/hifigan_train/`; `model_best.pth` is selected by validation mel loss. The original training configuration and Python/package versions are recorded in the downloaded `config.yaml` and `environment.txt`. The demo dependencies are pinned in `requirements.txt`.

## Credits

Based on [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[MIT](LICENSE)

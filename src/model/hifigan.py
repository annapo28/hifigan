import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm, weight_norm

# HiFi-GAN: https://arxiv.org/abs/2010.05646


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations=(1, 3, 5)):
        super().__init__()
        # Appendix A.1: "In the ResBlock of V1 and V2, 2 convolution layers
        # and 1 residual connection are stacked 3 times."
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        weight_norm(
                            nn.Conv1d(
                                channels,
                                channels,
                                kernel_size,
                                dilation=dilation,
                                padding=dilation * (kernel_size - 1) // 2,
                            )
                        ),
                        weight_norm(
                            nn.Conv1d(
                                channels,
                                channels,
                                kernel_size,
                                padding=(kernel_size - 1) // 2,
                            )
                        ),
                    ]
                )
                for dilation in dilations
            ]
        )

    def forward(self, x):
        for conv1, conv2 in self.layers:
            residual = conv1(F.leaky_relu(x, 0.1))
            residual = conv2(F.leaky_relu(residual, 0.1))
            x = x + residual
        return x


class Generator(nn.Module):
    def __init__(self, n_mels=80, channels=512):
        super().__init__()
        self.input_conv = weight_norm(nn.Conv1d(n_mels, channels, 7, padding=3))
        self.upsamples = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        # Section 2.2: "Every transposed convolution is followed by a
        # multi-receptive field fusion (MRF) module"
        for stride, kernel_size in ((8, 16), (8, 16), (2, 4), (2, 4)):
            self.upsamples.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        channels // 2,
                        kernel_size,
                        stride=stride,
                        padding=(kernel_size - stride) // 2,
                    )
                )
            )
            channels //= 2
            self.resblocks.append(
                nn.ModuleList([ResBlock(channels, k) for k in (3, 7, 11)])
            )
        self.output_conv = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel, **batch):
        x = self.input_conv(mel)
        for upsample, blocks in zip(self.upsamples, self.resblocks):
            x = upsample(F.leaky_relu(x, 0.1))
            x = sum(block(x) for block in blocks) / len(blocks)
        audio = torch.tanh(self.output_conv(F.leaky_relu(x, 0.1)))
        return {"audio_pred": audio}


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        channels = (1, 32, 128, 512, 1024, 1024)
        self.layers = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        channels[i],
                        channels[i + 1],
                        (5, 1),
                        stride=(3 if i < 4 else 1, 1),
                        padding=(2, 0),
                    )
                )
                for i in range(len(channels) - 1)
            ]
        )
        self.output_conv = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, audio):
        padding = (-audio.shape[-1]) % self.period
        if padding:
            audio = F.pad(audio, (0, padding), mode="reflect")
        x = audio.reshape(audio.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.output_conv(x)
        features.append(x)
        return x.flatten(1), features


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # Section 2.3: "We set the periods to [2, 3, 5, 7, 11] to avoid
        # overlaps as much as possible."
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(period) for period in (2, 3, 5, 7, 11)]
        )

    def forward(self, audio):
        return [discriminator(audio) for discriminator in self.discriminators]


class ScaleDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm=False):
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm
        self.layers = nn.ModuleList(
            [
                norm(
                    nn.Conv1d(
                        in_channels,
                        out_channels,
                        kernel_size,
                        stride=stride,
                        groups=groups,
                        padding=(kernel_size - 1) // 2,
                    )
                )
                for in_channels, out_channels, kernel_size, stride, groups in (
                    (1, 128, 15, 1, 1),
                    (128, 128, 41, 2, 4),
                    (128, 256, 41, 2, 16),
                    (256, 512, 41, 4, 16),
                    (512, 1024, 41, 4, 16),
                    (1024, 1024, 41, 1, 16),
                    (1024, 1024, 5, 1, 1),
                )
            ]
        )
        self.output_conv = norm(nn.Conv1d(1024, 1, 3, padding=1))

    def forward(self, audio):
        x = audio
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.output_conv(x)
        features.append(x)
        return x.flatten(1), features


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # Section 2.3: "Weight normalization is applied except for the first
        # sub-discriminator, which operates on raw audio."
        self.discriminators = nn.ModuleList(
            [ScaleDiscriminator(use_spectral_norm=(i == 0)) for i in range(3)]
        )
        self.pool = nn.AvgPool1d(4, stride=2, padding=2)

    def forward(self, audio):
        outputs = []
        for i, discriminator in enumerate(self.discriminators):
            if i:
                audio = self.pool(audio)
            outputs.append(discriminator(audio))
        return outputs

from torch import nn
from torch.nn import functional as F


class HiFiGANLoss(nn.Module):
    def __init__(self, feature_matching_weight=2, mel_weight=45):
        super().__init__()
        self.feature_matching_weight = feature_matching_weight
        self.mel_weight = mel_weight

    def discriminator(self, real_outputs, fake_outputs):
        loss = sum(
            (real_score - 1).square().mean() + fake_score.square().mean()
            for (real_score, _), (fake_score, _) in zip(real_outputs, fake_outputs)
        )
        return {"discriminator_loss": loss}

    def forward(self, real_outputs, fake_outputs, mel_pred, mel_target, **batch):
        adversarial_loss = sum((score - 1).square().mean() for score, _ in fake_outputs)
        feature_matching_loss = sum(
            F.l1_loss(fake_feature, real_feature.detach())
            for (_, real_features), (_, fake_features) in zip(
                real_outputs, fake_outputs
            )
            for real_feature, fake_feature in zip(real_features, fake_features)
        )
        mel_loss = F.l1_loss(mel_pred, mel_target.detach())
        loss = (
            adversarial_loss
            + self.feature_matching_weight * feature_matching_loss
            + self.mel_weight * mel_loss
        )
        return {
            "loss": loss,
            "adversarial_loss": adversarial_loss,
            "feature_matching_loss": feature_matching_loss,
            "mel_loss": mel_loss,
        }

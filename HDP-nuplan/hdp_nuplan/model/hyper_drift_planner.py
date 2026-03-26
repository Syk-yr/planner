import torch
import torch.nn as nn

from hdp_nuplan.model.module.encoder import Encoder
from hdp_nuplan.model.module.drift_decoder import Decoder,SegDecoder


class Hyper_Drift_Planner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Hyper_Drift_Planner_Encoder(config)
        self.decoder = Hyper_Drift_Planner_Decoder(config)

    def forward(self, inputs):
        encoder_outputs = self.encoder(inputs)
        decoder_outputs = self.decoder(encoder_outputs, inputs)
        return encoder_outputs, decoder_outputs


class Hyper_Drift_Planner_Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        self.apply(_basic_init)

        nn.init.normal_(self.encoder.pos_emb.weight, std=0.02)
        nn.init.normal_(self.encoder.neighbor_encoder.type_emb.weight, std=0.02)
        nn.init.normal_(self.encoder.lane_encoder.speed_limit_emb.weight, std=0.02)
        nn.init.normal_(self.encoder.lane_encoder.traffic_emb.weight, std=0.02)

    def forward(self, inputs):
        return self.encoder(inputs)


class Hyper_Drift_Planner_Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.segment:
            self.decoder = SegDecoder(config)
        else:
            self.decoder = Decoder(config)

    def forward(self, encoder_outputs, inputs):
        return self.decoder(encoder_outputs, inputs)
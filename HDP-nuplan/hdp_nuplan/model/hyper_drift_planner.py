import torch
import torch.nn as nn

from hdp_nuplan.model.module.encoder import Encoder
from hdp_nuplan.model.module.drift_decoder2 import ModeDecoder23, SegModeDecoder23
from hdp_nuplan.model.module.drift_decoder25 import SegModeDecoder25


class Hyper_Drift_Planner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Hyper_Drift_Planner_Encoder(config)
        self.decoder = Hyper_Drift_Planner_Decoder2(config)
        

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
        if hasattr(self.encoder, "pos_emb"):
            nn.init.normal_(self.encoder.pos_emb.weight, std=0.02)

        if hasattr(self.encoder, "neighbor_encoder") and hasattr(self.encoder.neighbor_encoder, "type_emb"):
            nn.init.normal_(self.encoder.neighbor_encoder.type_emb.weight, std=0.02)

        nn.init.normal_(self.encoder.lane_encoder.speed_limit_emb.weight, std=0.02)
        nn.init.normal_(self.encoder.lane_encoder.traffic_emb.weight, std=0.02)

    def forward(self, inputs):
        return self.encoder(inputs)


class Hyper_Drift_Planner_Decoder2(nn.Module):
    def __init__(self, config):
        super().__init__()
        is_seg_decoder = getattr(config, "is_seg_decoder", False)
        if is_seg_decoder:
            if getattr(config, "seg_tokenization", "vector") == "new_vector":
                self.decoder = SegModeDecoder25(config)
                print("Decoder: SegModeDecoder25")
            else:
                self.decoder = SegModeDecoder23(config)
                print("Decoder: SegModeDecoder23")
        else:
            self.decoder = ModeDecoder23(config)

    def forward(self, encoder_outputs, inputs):
        return self.decoder(encoder_outputs, inputs)
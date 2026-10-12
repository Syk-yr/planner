import torch
import torch.nn as nn

from hdp_nuplan.model.module.encoder import Encoder,JAEncoder,JASegEncoder
from hdp_nuplan.model.module.drift_decoder import Decoder,SegDecoder2, SegJADecoder, ModeSegDecoder2,ModeDecoder,JAModeDecoder,ModeDecoder3,SegModeDecoder3
from hdp_nuplan.model.module.drift_decoder2 import ModeDecoder23, SegModeDecoder23, TimeSegModeDecoder23
from hdp_nuplan.model.module.drift_decoder25 import SegModeDecoder25


class Hyper_Drift_Planner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Hyper_Drift_Planner_Encoder(config)
        DECODER2 = getattr(config, "DECODER2", False)
        if DECODER2:
            self.decoder = Hyper_Drift_Planner_Decoder2(config)
        else:
            self.decoder = Hyper_Drift_Planner_Decoder(config)

        # CFG settings
        self.cfg_prob = float(getattr(config, "cfg_prob", 0.3))
        self.cfg_type = getattr(config, "cfg_type", "neighbors")
        self.cfg_neighbor_num = int(getattr(config, "cfg_neighbor_num", 10))
        self.use_cfg = bool(getattr(config, "use_cfg_cond", False))

    # --------------------------------------------------
    # 1. Generate cfg_flags
    # --------------------------------------------------
    def _build_cfg_flags(self, inputs):
        """
        cfg_flags:
            1: conditioned, keep condition inputs
            0: unconditioned, mask condition inputs
        training:[B]
        inference + use_cfg: [2B] = [1...1, 0...0]
        inference + no cfg: [B] = [1...1]
        """

        ref = inputs["neighbor_agents_past"]
        B = ref.shape[0]
        device = ref.device

        if "cfg_flags" in inputs and inputs["cfg_flags"] is not None:
            cfg_flags = inputs["cfg_flags"].to(device=device)
            cfg_flags = cfg_flags.view(-1).long()
            return cfg_flags

        if self.training:
            cfg_flags = (torch.rand(B, device=device) > self.cfg_prob).long()
        else:
            if self.use_cfg:
                cfg_flags = torch.cat(
                    [
                        torch.ones(B, device=device, dtype=torch.long),
                        torch.zeros(B, device=device, dtype=torch.long),
                    ],
                    dim=0,
                )
            else:
                cfg_flags = torch.ones(B, device=device, dtype=torch.long)
        return cfg_flags

    # --------------------------------------------------
    # 2. Expand inputs for inference CFG
    # --------------------------------------------------
    def _expand_inputs_for_cfg(self, inputs, cfg_flags):
        """
        推理 CFG 时需要把输入从 B 扩展到 2B。
        注意： cfg_flags = [1...1, 0...0]
        因此输入必须扩展成： [x1, x2, ..., xB, x1, x2, ..., xB]
        不能使用 repeat_interleave(2)，否则会变成： [x1, x1, x2, x2, ...]
        这会和 cfg_flags 的顺序错位。
        """
        ref = inputs["neighbor_agents_past"]
        B = ref.shape[0]

        if cfg_flags.shape[0] == B:
            cfg_inputs = dict(inputs)
            cfg_inputs["cfg_flags"] = cfg_flags
            return cfg_inputs

        if cfg_flags.shape[0] != 2 * B:
            raise ValueError(
                f"cfg_flags should have shape [B] or [2B], "
                f"but got {tuple(cfg_flags.shape)}, B={B}"
            )
        cfg_inputs = {}
        for k, v in inputs.items():
            if k == "cfg_flags":
                continue
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B:
                cfg_inputs[k] = torch.cat([v, v], dim=0)
            else:
                cfg_inputs[k] = v
        cfg_inputs["cfg_flags"] = cfg_flags
        return cfg_inputs

    # --------------------------------------------------
    # 3. Apply CFG mask
    # --------------------------------------------------
    def _apply_cfg_mask(self, inputs):
        """
        保证 mask 后的 inputs 仍然满足 decoder 的 extract_common_inputs 协议：
            route_lanes:        [B_cfg, P, V, D]
            ego_current_state:  [B_cfg, ...]
            cfg_flags:          [B_cfg]
        """
        cfg_inputs = dict(inputs)
        cfg_flags = cfg_inputs["cfg_flags"].view(-1).long()

        B_cfg = cfg_flags.shape[0]
        cfg_type = self.cfg_type

        if cfg_type in ["none", None]:
            return cfg_inputs

        # --------------------------------------------------
        # neighbors CFG
        # --------------------------------------------------
        if cfg_type in ["neighbors", "all"]:
            key = "neighbor_agents_past"
            if key in cfg_inputs and cfg_inputs[key] is not None:
                x = cfg_inputs[key].clone()

                assert x.shape[0] == B_cfg, (
                    f"{key}.shape[0]={x.shape[0]} does not match "
                    f"cfg_flags.shape[0]={B_cfg}"
                )

                # x: [B, N, T, D]
                neighbor_num = x.shape[1]
                cfg_neighbor_num = min(self.cfg_neighbor_num, neighbor_num)

                mask_flags = cfg_flags.view(
                    B_cfg, *([1] * (x.dim() - 1))
                ).to(dtype=x.dtype, device=x.device)

                full_mask = torch.ones_like(x)
                full_mask[:, :cfg_neighbor_num] = mask_flags

                cfg_inputs[key] = x * full_mask

        # --------------------------------------------------
        # lanes CFG
        # --------------------------------------------------
        if cfg_type in ["lanes", "all"]:
            key = "lanes"
            if key in cfg_inputs and cfg_inputs[key] is not None:
                x = cfg_inputs[key].clone()

                assert x.shape[0] == B_cfg, (
                    f"{key}.shape[0]={x.shape[0]} does not match "
                    f"cfg_flags.shape[0]={B_cfg}"
                )

                mask_flags = cfg_flags.view(
                    B_cfg, *([1] * (x.dim() - 1))
                ).to(dtype=x.dtype, device=x.device)

                cfg_inputs[key] = x * mask_flags

        # --------------------------------------------------
        # route_lanes CFG
        # --------------------------------------------------
        if cfg_type in ["route_lanes", "routes", "all"]:
            key = "route_lanes"
            if key in cfg_inputs and cfg_inputs[key] is not None:
                x = cfg_inputs[key].clone()

                assert x.shape[0] == B_cfg, (
                    f"{key}.shape[0]={x.shape[0]} does not match "
                    f"cfg_flags.shape[0]={B_cfg}"
                )

                mask_flags = cfg_flags.view(
                    B_cfg, *([1] * (x.dim() - 1))
                ).to(dtype=x.dtype, device=x.device)

                cfg_inputs[key] = x * mask_flags

        return cfg_inputs

    # --------------------------------------------------
    # 4. Build CFG inputs
    # --------------------------------------------------
    def build_cfg_inputs(self, inputs):
        cfg_flags = self._build_cfg_flags(inputs)
        cfg_inputs = self._expand_inputs_for_cfg(inputs, cfg_flags)
        cfg_inputs = self._apply_cfg_mask(cfg_inputs)
        return cfg_inputs

    # --------------------------------------------------
    # 6. Forward
    # --------------------------------------------------
    def forward(self, inputs):
        """
        Training:
            cfg_inputs batch = B
            cfg_flags: [B]

        Inference + use_cfg=True:
            cfg_inputs batch = 2B
            cfg_flags: [2B] = [1...1, 0...0]

        Inference + use_cfg=False:
            cfg_inputs batch = B
            cfg_flags: [B] = [1...1]
        """
        if self.use_cfg:
            inputs = self.build_cfg_inputs(inputs)

        encoder_outputs = self.encoder(inputs)
        decoder_outputs = self.decoder(encoder_outputs, inputs)
        return encoder_outputs, decoder_outputs

class Hyper_Drift_Planner_Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        use_ja = getattr(config, "use_ja", False)
        is_seg_decoder = getattr(config, "is_seg_decoder", False)

        if is_seg_decoder and use_ja:
            self.encoder = JASegEncoder(config)
        elif use_ja:
            self.encoder = JAEncoder(config)
        else:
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


class Hyper_Drift_Planner_Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        is_mode_decoder = getattr(config, "is_mode_decoder", False)
        use_ja = getattr(config, "use_ja", False)
        is_seg_decoder = getattr(config, "is_seg_decoder", False)
        gen_per_label = getattr(config, "gen_per_label", 1)

        if is_mode_decoder:
            if is_seg_decoder and gen_per_label < 0:
                self.decoder = SegModeDecoder3(config)
                print("Decoder: SegModeDecoder3")
            elif is_seg_decoder:
                self.decoder = ModeSegDecoder2(config)
                print("Decoder: ModeSegDecoder2")
            elif use_ja:
                self.decoder = JAModeDecoder(config)
                print("Decoder: JAModeDecoder")
            elif  gen_per_label < 0:
                self.decoder = ModeDecoder3(config)
                print("Decoder: ModeDecoder3")
            else:
                self.decoder = ModeDecoder(config)
                print("Decoder: ModeDecoder")
        elif use_ja:
            self.decoder = SegJADecoder(config)
        elif is_seg_decoder:
            self.decoder = SegDecoder2(config)
            print("Decoder: SegDecoder2")
        else:
            self.decoder = Decoder(config)
            print("Decoder: Decoder")

    def forward(self, encoder_outputs, inputs):
        return self.decoder(encoder_outputs, inputs)


class Hyper_Drift_Planner_Decoder2(nn.Module):
    def __init__(self, config):
        super().__init__()

        is_seg_decoder = getattr(config, "is_seg_decoder", False)
        
        if is_seg_decoder:
            if getattr(config, "seg_tokenization", "vector") == "time":
                self.decoder = TimeSegModeDecoder23(config)
                print("Decoder: TimeSegModeDecoder23")
            elif getattr(config, "seg_tokenization", "vector") == "new_vector":
                self.decoder = SegModeDecoder25(config)
                print("Decoder: SegModeDecoder25")
            else:
                self.decoder = SegModeDecoder23(config)
                print("Decoder: SegModeDecoder23")
        else:
            self.decoder = ModeDecoder23(config)

    def forward(self, encoder_outputs, inputs):
        return self.decoder(encoder_outputs, inputs)
"""DiffusionDrive sensor/status/query encoder; root-level checkpoint keys preserved."""
import torch
from torch import nn
from navsim.agents.diffusiondrive.transfuser_backbone import TransfuserBackbone


class TransfuserSceneEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self._query_splits = [1, config.num_bounding_boxes]
        self._backbone = TransfuserBackbone(config)
        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(8, config.tf_d_model)

    def _build_query_decoder(self):
        # V2 calls this after its semantic head, preserving initialization order.
        cfg = self._config
        layer = nn.TransformerDecoderLayer(d_model=cfg.tf_d_model, nhead=cfg.tf_num_head,
            dim_feedforward=cfg.tf_d_ffn, dropout=cfg.tf_dropout, batch_first=True)
        self._tf_decoder = nn.TransformerDecoder(layer, cfg.tf_num_layers)

    def _encode_sensor_features(self, features):
        upscale, bev, _ = self._backbone(features['camera_feature'], features['lidar_feature'])
        status = self._status_encoding(features['status_feature'])
        tokens = self._bev_downscale(bev).flatten(-2, -1).permute(0, 2, 1)
        keyval = torch.cat([tokens, status[:, None]], dim=1)
        if keyval.shape[1] != self._keyval_embedding.num_embeddings:
            raise ValueError('DiffusionDrive scene encoding requires an 8x8 backbone BEV')
        keyval = keyval + self._keyval_embedding.weight[None]
        return upscale, bev.shape[2:], keyval, status

    def _encode_queries(self, keyval):
        query = self._query_embedding.weight[None].repeat(keyval.shape[0], 1, 1)
        return self._tf_decoder(query, keyval)

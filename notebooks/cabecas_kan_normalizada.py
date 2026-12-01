# -*- coding: utf-8 -*-
"""Plugin: cabeça KAN com as entradas mantidas dentro da grade (pedido do orientador, 29/11/2026).

Na KAN (d) do protocolo único, só 46-64 % das entradas da 2ª camada caem na grade base
[-1, 1]. Aqui cada camada recebe z = tanh(LN(x)), com LN = LayerNorm sem parâmetros:
|z| <= 1 por construção, logo toda entrada fica na grade base. O resto não muda:

* KN  = KAN [2048, 128, K] da efficient-kan, grade 10, ordem 3 (a mesma de (d)).
  Os mesmos parâmetros de (d) e a mesma ordem de inicialização.
* CN  = MLP isoparamétrica (c) com a mesma normalização antes de cada Linear. É o
  controle: separa o efeito da normalização do efeito da KAN.

A normalização vale para a camada inteira (termo base e spline): é o que define a entrada
da KANLinear, e assim a efficient-kan não é modificada.

Não altera o protocolo_comum.py. Carregue com pc.carregar_plugin(caminho).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import protocolo_comum as pc

VERSAO = "1.0.0"
EXPERIMENTO = {"es": "kan_normalizada", "dist": "kan_normalizada_mlsd"}
CABECAS = {"KN": "kan_norm", "CN": "mlp_iso_norm"}
CONFIGS = {
    "es": {i: f"resnet152__{c}" for i, c in CABECAS.items()},
    "dist": {i: f"mlsd__resnet152__{c}" for i, c in CABECAS.items()},
}
PARAMS_KN = {2: 3_936_000, 3: 3_937_920}


def normalizar(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(F.layer_norm(x, x.shape[-1:]))


class CabecaKANNormalizada(nn.Module):
    def __init__(self, in_f: int, n: int):
        super().__init__()
        self.kan = pc._CABECAS["kan"](in_f, n)

    def forward(self, x):
        for camada in self.kan.layers:
            x = camada(normalizar(x))
        return x


class CabecaMLPNormalizada(nn.Module):
    def __init__(self, in_f: int, n: int):
        super().__init__()
        self.mlp = pc._CABECAS["mlp_iso"](in_f, n)   # Linear, ReLU, Linear

    def forward(self, x):
        l1, ativ, l2 = self.mlp
        return l2(normalizar(ativ(l1(normalizar(x)))))


pc.registrar_cabeca(CABECAS["KN"], lambda in_f, n, **kw: CabecaKANNormalizada(in_f, n))
pc.registrar_cabeca(CABECAS["CN"], lambda in_f, n, **kw: CabecaMLPNormalizada(in_f, n))
for _t, _cfgs in CONFIGS.items():
    for _i, _nome in _cfgs.items():
        pc.registrar_config(_nome, {"backbone": "resnet152", "cabecas": {_t: CABECAS[_i]},
                                    "descricao": f"{_i} {_t}: ResNet-152 + {CABECAS[_i]}"})


def montar_fila(ids, sementes, coluna_dobra_dist, dobras=range(pc.N_DOBRAS)):
    """Ordem semente -> tarefa -> cabeça -> dobra: saldo curto deixa sementes inteiras prontas."""
    return [
        {"experimento": EXPERIMENTO[t], "config": CONFIGS[t][i], "semente": int(s), "dobra": int(d),
         "coluna_dobra": "fold" if t == "es" else coluna_dobra_dist(d)}
        for s in sementes for t in ("es", "dist") for i in ids for d in dobras
    ]


def checar() -> dict:
    """Parâmetros iguais aos de (d)/(c), mesma inicialização e 100 % das entradas na grade base."""
    out = {}
    for n in (2, 3):
        torch.manual_seed(1)
        kn = pc._CABECAS["kan_norm"](2048, n)
        torch.manual_seed(1)
        d = pc._CABECAS["kan"](2048, n)
        assert sum(p.numel() for p in kn.parameters()) == PARAMS_KN[n]
        assert all(torch.equal(a, b) for a, b in zip(kn.parameters(), d.parameters()))
        cn, c = pc._CABECAS["mlp_iso_norm"](2048, n), pc._CABECAS["mlp_iso"](2048, n)
        assert sum(p.numel() for p in cn.parameters()) == sum(p.numel() for p in c.parameters())
        vistos = []
        ganchos = [m.register_forward_pre_hook(lambda _m, a: vistos.append(a[0].detach())) for m in kn.kan.layers]
        kn(torch.relu(torch.randn(16, 2048)) * 4).square().mean().backward()
        for g in ganchos:
            g.remove()
        assert len(vistos) == 2 and all(float(v.abs().max()) <= 1 for v in vistos)
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in kn.parameters())
        out[n] = [round(float((v.abs() > 0.99).float().mean()), 4) for v in vistos]   # fração saturada
    return out

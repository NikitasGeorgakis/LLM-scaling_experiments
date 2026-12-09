"""Verbatim copy of three functions from Model/OT-DUS.py of
github.com/voalmciaf/OpT-DeUS, commit 930c5d84ef555cb284b0efadf4f49e28e8afc058
(Cao, Wang & Aletras, "Optimal transport depth up-scaling"), Apache License 2.0
(see LICENSE in this directory). Only these functions are copied, unchanged
(the module-level script that loads and saves models is omitted); the imports
below are the ones these functions use. Used by test_r8.py as the reference
against which r8_constructions.otdus_fuse(variant="released") is checked for
exact equality.
"""
import ot
import torch


def compute_ot_mapping(W1, W2, reg=0.06,numItermax=10000): # Solve OT Problem (cf. line 7)
    M = torch.cdist(W1, W2, p=2)  # Initialize Cost Matrix (cf. line 4)
    T = ot.sinkhorn(torch.ones(W1.shape[0])/W1.shape[0], torch.ones(W2.shape[0])/W2.shape[0],
                    M, reg,numItermax=10000)  # Initialize alpha and beta (cf. line 3)
    return T

def apply_mapping(W, T): #(cf. line 8)
    return T.T @ W

def average_weight_ot(previous_index, next_index, model):
    previous = model.model.layers[previous_index].state_dict()
    next = model.model.layers[next_index].state_dict()
    T_cache = {}
    fused_weight = {}
    for key in previous:
        W1, W2 = previous[key], next[key] # setting T_in by TMF (cf. line 5)
        if key in ["input_layernorm.weight"]: #T_in = identity (cf. line 6)
            fused_weight[key] = (previous[key] + next[key]) / 2 #(cf. line 9)
        if key in ["self_attn.q_proj.weight","self_attn.k_proj.weight"
            ,"self_attn.v_proj.weight"]: #T_in = identity (cf. line 6)
            T_out = compute_ot_mapping(W1, W2)
            T_cache[key] = T_out
            W1_aligned = apply_mapping(W1, T_out)
            fused_weight[key] = (W1_aligned + W2) / 2 #(cf. line 9)
        if key in["self_attn.o_proj.weight","mlp.down_proj.weight"]: #T_in = identity (cf. line 6)
            T_out = compute_ot_mapping(W1, W2)
            T_cache[key] = T_out
            W1_aligned = apply_mapping(W1, T_out)
            fused_weight[key] = (W1_aligned + W2) / 2 #(cf. line 9)
        if key == "post_attention_layernorm.weight":
            T_in = T_cache["self_attn.o_proj.weight"]
            I = torch.zeros_like(T_in)
            I.fill_diagonal_(1.0)
            T_in = 0.5 * T_in + 0.5 * I # T_in is averaged from both residual paths
            T_cache[key] = T_in
            W1_aligned =W1 @ T_in #(cf. line 6)
            fused_weight[key] = (W1_aligned + W2) / 2 #(cf. line 9)
        if key in ["mlp.gate_proj.weight","mlp.up_proj.weight"]: #T_in=T_{O_proj}
            T_in = T_cache["self_attn.o_proj.weight"]
            W1 = W1 @ T_in #(cf. line 6)
            T_out = compute_ot_mapping(W1, W2)
            T_cache[key] = T_out
            W1_aligned = apply_mapping(W1,T_out)
            fused_weight[key] = (W1_aligned + W2) / 2 #(cf. line 9)

    return fused_weight


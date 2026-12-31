# OT-DUS initialization

This directory implements the initialization in [Cao, Wang and Aletras (2026)](https://aclanthology.org/2026.findings-emnlp.520.pdf), Table 1, Algorithm 1, Section 5.1 and Appendix A. The original transformer blocks are preserved. For 16 blocks, the eight new blocks follow original blocks 8 through 15 (one-based). All pairs refer to the original ordering. Weights are fused before both residual output projections are set to zero. The code performs no training.

## Interpretation

- Form the Euclidean cost from the original rows at line 4. Use uniform probability marginals and Sinkhorn regularization 0.06. The implementation uses log-domain updates in float64, rejects relative marginal errors above 1e-9 and raises on nonconvergence after 10,000 iterations. The tolerance, precision and iteration limit are numerical choices.
- Use the raw coupling in the matrix product. For gate and up, apply the attention output plan on the input side. The released implementation at revision 930c5d8 forms these two costs after the input mapping. This implementation keeps the cost order of the printed algorithm.
- Table 1 assigns the same maps on both sides of normalization. We follow the released vector convention and apply the channel map once to the first RMSNorm scale vector before averaging. The input norm uses the identity and the post-attention norm uses the mean of the identity and the attention output plan.
- In a pre-normalized, bias-free Llama with finite activations, both added residuals vanish. Before training this leaves the logits unchanged for fixed token positions. The identity by itself cannot test the internal alignment, so the tests also compare the fused weights against an independent implementation.

## Reproduce the checks

Run from this directory. NumPy and SciPy suffice for the first command. The second uses PyTorch and Transformers. The third needs only the Python standard library.

    python3 -m unittest -v test_otdus_paper.py
    python3 initialize_otdus.py --smoke
    python3 check_r8_identity.py ../review/r8/preflight.json

The first command tests the transport and expansion, including a case in which the two possible gate and up cost orders differ. The second uses a small randomly initialized 16-layer Llama, seed 0, hidden width 32, MLP width 64, four query heads and two key/value heads. It checks all eight insertions together, two sequences of length 16, preservation of the original parameters, cache indexing and checkpoint reload. The archived R8 V2 record instead checks separate single insertions on the pretrained Llama-3.2-1B using the released calculation with zeroing restored. Neither the synthetic probe nor V2 is an evaluation of a trained expanded model.

## Apply to local weights

    python3 initialize_otdus.py --source /path/to/local-llama --output /path/to/new-directory

The source must be an unpacked, unquantized, bias-free Llama checkpoint with a positive even layer count and local safetensors weights. The CPU implementation materializes dense couplings, up to 8192 by 8192 for the MLP of Llama-3.2-1B. This can be slow and memory intensive. It loads no remote code and does not fetch model weights. It checks a deterministic logit probe and writes the expanded checkpoint plus initialization.json to a new directory. Reuse the source tokenizer. Indices in the manifest are zero-based. The in-memory model freezes the original weights. When resuming for training, reapply the trainable mask from inserted_indices because requires_grad is not serialized with the weights.

The original R8 and R14 tables remain measurements of single-block ablations without final zeroing. No historical result is regenerated or overwritten by this program.

Tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.8.0 (CPU), Transformers 4.57.6 and safetensors 0.8.0.

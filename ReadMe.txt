mini-llm
========

Overview
--------

mini-llm is an experimental, from-scratch C++ implementation of a small
decoder-only Transformer language model. The repository includes a byte-level
Byte Pair Encoding (BPE) tokenizer, tensor-like matrix operations, attention
layers, Transformer blocks, manual backpropagation, an Adam-style optimizer,
and a console training/generation program.

The project is intended as an implementation and learning experiment. It is
not a production inference runtime and does not aim to match the scale or
performance of modern general-purpose LLMs.

Architecture
------------

The model pipeline is:

1. Byte-level BPE tokenization.
2. Token embedding lookup.
3. Sinusoidal positional encoding.
4. A stack of pre-normalized Transformer blocks.
5. A linear projection to vocabulary-sized next-token logits.

Each Transformer block contains:

* RMSNorm before the attention sublayer.
* Causal self-attention, either single-head Attention or MultiHeadAttention.
* A residual connection around the attention sublayer.
* RMSNorm before a two-layer feed-forward network with GELU activation.
* A second residual connection around the feed-forward sublayer.

The multi-head implementation projects Q, K and V, splits their feature
columns into heads, applies scaled dot-product attention independently to
each head, concatenates the results, and applies an output projection.
Causal masking prevents a token position from attending to later positions.

Neural-network core
-------------------

The mini_llm_core library implements the main numerical and model components:

* Matrix and Vector storage and operations, including matrix multiplication,
  transpose, column slicing/concatenation, softmax, GELU and their gradients.
* Linear layers with weight and bias gradients.
* Token embeddings with scatter-add gradient accumulation.
* Scaled dot-product attention and multi-head attention, including causal
  masking and backward propagation.
* RMSNorm, sinusoidal positional encoding, Transformer blocks and a model
  that chains embeddings, blocks and an output projection.
* Cross-entropy loss and its gradient.
* Adam-style parameter updates with first- and second-moment estimates.

Training and generation demo
----------------------------

The active console program in mini-llm/Source.cpp builds a small model using
the following configuration:

* Model width: 64
* Transformer blocks: 2
* Attention heads: 4
* Feed-forward width: 256 (4 times the model width)
* Context window: 64 tokens
* Training loop: up to 15,000 randomly sampled next-token prediction steps
* Learning rate: 0.001

The training corpus is read from mini-llm/conversations.txt. Each training
sample is a context window and the same window shifted by one token, so the
objective is next-token prediction. The demo periodically prints loss and
greedy-decoded output.

The program first attempts to load a tokenizer from the relative path
..\Vocabs\Hello\token1K.bin. If that file is unavailable, it trains a
1,024-token tokenizer from the corpus in memory. The repository also contains
separate tokenizer-training utilities and a zipped vocabulary artifact.

Tokenizer
---------

The core Tokenizer starts with all 256 possible byte values and learns BPE
merge rules from a corpus. Encoding applies learned merges in rank order;
decoding expands token IDs back to their original byte sequences. Working at
the byte level means arbitrary UTF-8 input can be represented without an
unknown-token fallback.

The repository contains two tokenizer-related utilities:

* TokenTest is a small standalone BPE training experiment.
* GuttenbergLibrary is a corpus/tokenizer utility that reads a configured
  text corpus, trains merges, reports progress and writes vocabulary files.

Validation
----------

Source.cpp contains numerical checks for matrix operations, activations,
attention, multi-head attention, Transformer blocks and cross-entropy.
It also compares selected analytical input gradients against central finite
differences. These checks are implemented with assertions in the console
program rather than in a separate automated test framework.

An end-to-end model backward pass is exercised for gradient-flow wiring,
although the source comments explicitly note that the test does not yet
compare all model parameter gradients against finite-difference references.

Build and run
-------------

The checked-in solution is a Visual Studio C++ solution using C++20 and
Windows/MSVC project files. It contains the mini-llm console application,
the mini_llm_core static library, TokenTest, and GuttenbergLibrary.

A Windows environment with a compatible Visual Studio C++ toolchain is the
intended build environment. The projects use the v145 toolset in their
configuration. Several data and vocabulary paths are relative to the
expected working directory, so the executables should be launched with the
working directory arranged to match those paths.

Current scope and limitations
------------------------------

* This is a small research/learning implementation. The demo uses a narrow
  model and short context, and training is performed on one sampled sequence
  at a time rather than batched data.
* The generation demo uses greedy argmax selection. It recomputes the model
  over the current context for each generated token; there is no KV cache.
* The code does not provide a production-grade inference API, model
  checkpointing/resume workflow, or a documented evaluation benchmark.
* Tokenizer serialization writes native binary representations and does not
  define a versioned, architecture-independent file format. Compatibility
  and input validation would need attention before treating vocabulary files
  as durable interchange artifacts.
* Matrix operations are straightforward scalar C++ loops; no SIMD, GPU
  backend, or optimized BLAS integration is present in this repository.
* Assertions are used for many dimension and numerical checks. A separate
  test target, broader edge-case coverage, and release-mode validation would
  improve robustness.
* The repository should document the provenance and licensing of the text
  corpora and vocabulary artifacts before they are redistributed or used
  outside this experiment.

Overall, the project demonstrates implementation of core Transformer and
tokenizer mechanics in C++, including manual gradient propagation and
training, rather than simply integrating an existing inference library.

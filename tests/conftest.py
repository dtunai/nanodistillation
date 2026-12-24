import os

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest
import torch

VOCAB = 48
PAD, EOS = 0, 1


def make_model(seed: int = 0, vocab: int = VOCAB):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=vocab,
        n_positions=96,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=2,
        eos_token_id=EOS,
        pad_token_id=PAD,
    )
    return GPT2LMHeadModel(config)


@pytest.fixture()
def student():
    return make_model(0)


@pytest.fixture()
def teacher():
    return make_model(1)


@pytest.fixture()
def prompts():
    return [[2, 5, 9, 11], [2, 7], [2, 30, 31, 32, 33, 34]]


def make_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": PAD, "<eos>": EOS, "<bos>": 2, **{f"w{i}": i for i in range(3, VOCAB)}}
    inner = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    inner.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=inner, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    return tokenizer


@pytest.fixture()
def tokenizer():
    return make_tokenizer()


@pytest.fixture()
def rows():
    return [
        {"prompt": "w5 w9 w11", "privileged_context": "w20 w21", "teacher_id": "math"},
        {"prompt": [{"role": "user", "content": "w7 w8"}], "privileged_context": "w22", "teacher_id": "code"},
        {"prompt": "w30 w31 w32 w33", "privileged_context": "w23 w24 w25", "teacher_id": "math"},
    ]

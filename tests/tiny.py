"""A tiny, random stand-in with the same design as Qwen3.5, for testing without a GPU or downloads."""


def tiny_model():
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (AutoModelForMultimodalLM, GenerationConfig, PreTrainedTokenizerFast,
                              Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor)
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    special = ["<pad>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
               "<|image_pad|>", "<|video_pad|>"]
    letters = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab=letters, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    template = ("{% for m in messages %}<|im_start|>{{m.role}}\n{% for c in m.content %}{% if c.type=='image' %}"
                "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{c.text}}{% endif %}{% endfor %}<|im_end|>\n"
                "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
                "{% if enable_thinking is defined and enable_thinking %}<think>\n{% endif %}{% endif %}")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<|im_end|>",
                                  additional_special_tokens=[special[1], *special[3:]])
    for name, token in (("image_token", special[5]), ("video_token", special[6]),
                        ("vision_bos_token", special[3]), ("vision_eos_token", special[4])):
        setattr(tok, name, token)
    number = tok.convert_tokens_to_ids
    processor = Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2), tokenizer=tok,
                                 video_processor=Qwen3VLVideoProcessor(), chat_template=template)
    config = Qwen3_5Config(
        text_config=dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=16,
                         linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[4, 2, 2],
                                              mrope_interleaved=True)),
        vision_config=dict(depth=2, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64,
                           patch_size=16, spatial_merge_size=2, num_position_embeddings=256,
                           deepstack_visual_indexes=[]),
        image_token_id=number(special[5]), video_token_id=number(special[6]),
        vision_start_token_id=number(special[3]), vision_end_token_id=number(special[4]))
    torch.manual_seed(0)
    model = AutoModelForMultimodalLM.from_config(config).eval()
    model.generation_config = GenerationConfig(eos_token_id=[number("<|im_end|>")], pad_token_id=tok.pad_token_id)
    return model, processor

"""Tiny synthetic tokenizer fixture; no network or pretrained weights."""
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


class HuggingFaceTests:
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        words=['[UNK]','<|endoftext|>','<|im_end|>','<|pad|>','<|im_start|>',
               'user','assistant','What','color','red','blue','?','is','2','+','4','.']
        core=Tokenizer(models.WordLevel({word:i for i,word in enumerate(words)},unk_token='[UNK]'))
        core.pre_tokenizer=pre_tokenizers.Whitespace()
        template="{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        cls.tokenizer=PreTrainedTokenizerFast(tokenizer_object=core,unk_token='[UNK]',
            bos_token='<|endoftext|>',eos_token='<|im_end|>',pad_token='<|pad|>',
            additional_special_tokens=['<|im_start|>'],chat_template=template)
        cls.text_config=dict(vocab_size=len(cls.tokenizer),hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            embed_scale=8.,use_valres=True,layer_types=['sliding_attention','full_attention'],
            sliding_window=8,bos_token_id=cls.tokenizer.bos_token_id,
            eos_token_id=cls.tokenizer.eos_token_id,pad_token_id=cls.tokenizer.pad_token_id)

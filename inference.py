from model.model import GenerativePretrainedTransformer
from pickle import load

import torch

from os import path


with open("dataset_tokenizer_python/token_vocab.pkl", "rb") as fp:
    vocab = load(fp)

START_TOKEN = 278 #with this training START_TOKEN 278 = "Once upon a time, "
MAX_NUM_TOKEN = 1024

gpt = GenerativePretrainedTransformer(
    vocab_size = len(vocab), 
    d_model = 128, 
    max_sequence_len = 128, 
    num_heads = 4, 
    num_attention_block = 4,
    hidden_dim = [512],
    lr = 1e-3,
    temperature=0.6
)


PATH_RELATIVE = "model_param.pt"


if path.exists(path.join(path.dirname(__file__), PATH_RELATIVE)):
    gpt.load(PATH_RELATIVE)
    print("loaded saved model")
else:
    raise FileNotFoundError(f"didn't find model at {path.join(path.dirname(__file__), PATH_RELATIVE)}")




curr_token_num = 0

current_gen = torch.tensor([START_TOKEN,], dtype=torch.int32)

while curr_token_num<MAX_NUM_TOKEN : 
    current_gen = gpt.inference(current_gen)
    
    if current_gen[-1] == len(vocab)-1: #last token is <|EOS|>
        #break before printing "<|EOS|>"
        break

    string = ""
    for token in current_gen:
        
        string+=vocab[token]
    print(string,'\n')